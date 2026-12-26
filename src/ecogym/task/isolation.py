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
4. Zero intra-side visible-to-scored leakage across all ordered task pairs ``(A, B)``
   within ``train`` and within ``holdout``: ``(fit(A) | uq(A)) & model_selection(B) == empty``.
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
    namespace: str | None = None


_PROVIDERS: dict[str, _PhysicalUnitRegistration] = {}


def _pool_key(reg: _PhysicalUnitRegistration) -> Any:
    if reg.namespace is not None:
        return ("ns", reg.namespace)
    try:
        hash(reg.provider)
    except TypeError:
        return ("id", id(reg.provider))
    return ("provider", reg.provider)


def register_physical_unit_provider(
    dataset_id: str,
    provider: StageUnitProvider,
    *,
    strict_disjoint: bool = False,
    ood_treatments: OodTreatmentExtractor | None = None,
    namespace: str | None = None,
) -> None:
    """Register a physical-unit inventory provider for ``dataset_id``."""

    _PROVIDERS[str(dataset_id)] = _PhysicalUnitRegistration(
        provider=provider,
        strict_disjoint=bool(strict_disjoint),
        ood_treatments=ood_treatments,
        namespace=namespace,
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

    from .spec import task_spec

    prefix = f"suite {suite_id}: " if suite_id else ""
    violations: list[str] = []
    strict_train_dev: set[tuple[Any, PhysicalUnit]] = set()
    strict_holdout_dev: set[tuple[Any, PhysicalUnit]] = set()
    strict_sealed: set[tuple[Any, PhysicalUnit]] = set()
    all_train_dev: set[tuple[Any, PhysicalUnit]] = set()
    all_holdout_dev: set[tuple[Any, PhysicalUnit]] = set()
    all_sealed: set[tuple[Any, PhysicalUnit]] = set()

    for side, refs, strict_dev_acc, all_dev_acc in (
        ("train", train_refs, strict_train_dev, all_train_dev),
        ("holdout", holdout_refs, strict_holdout_dev, all_holdout_dev),
    ):
        side_tasks: list[tuple[str, bool, set[tuple[Any, PhysicalUnit]], set[tuple[Any, PhysicalUnit]]]] = []
        for ref in refs:
            try:
                spec = task_spec(ref)
            except (KeyError, ValueError):
                continue
            reg = _PROVIDERS.get(spec.dataset)
            if reg is None:
                continue
            if len(spec.episodes) != 1:
                if reg.strict_disjoint:
                    violations.append(
                        f"{prefix}{ref} ({side}) uses strict physical isolation dataset {spec.dataset!r} "
                        f"but has {len(spec.episodes)} episodes (expected 1)"
                    )
                continue
            ep = spec.episodes[0]
            stages = reg.provider(spec.dataset, ep)
            if stages is None:
                if reg.strict_disjoint:
                    violations.append(
                        f"{prefix}{ref} ({side}) uses strict physical isolation dataset {spec.dataset!r} "
                        f"but physical units could not be resolved for episode {ep!r}"
                    )
                continue
            pool = _pool_key(reg)
            vis_raw = set().union(
                stages.get("calibration_fit", set()),
                stages.get("calibration_uq", set()),
            )
            ms_raw = set(stages.get("model_selection", set()))
            dev_raw = set().union(vis_raw, ms_raw)
            sealed_raw = set().union(stages.get("validation", set()), stages.get("final_test", set()))
            vis_ns = {(pool, unit) for unit in vis_raw}
            ms_ns = {(pool, unit) for unit in ms_raw}
            dev_ns = {(pool, unit) for unit in dev_raw}
            sealed_ns = {(pool, unit) for unit in sealed_raw}
            all_dev_acc.update(dev_ns)
            all_sealed.update(sealed_ns)
            side_tasks.append((ref, bool(reg.strict_disjoint), vis_ns, ms_ns))
            if not reg.strict_disjoint:
                continue
            strict_dev_acc.update(dev_ns)
            strict_sealed.update(sealed_ns)
            if dev_raw & sealed_raw:
                violations.append(
                    f"{prefix}{ref} ({side}) overlaps {len(dev_raw & sealed_raw)} physical dev/sealed units"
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

        # Check #4: zero intra-side visible (calibration_fit | calibration_uq) -> scored (model_selection) leakage
        # across every ordered task pair (A, B) within train and within holdout for strict_disjoint suites.
        for ref_a, strict_a, vis_a, _ms_a in side_tasks:
            for ref_b, strict_b, _vis_b, ms_b in side_tasks:
                if not (strict_a or strict_b):
                    continue
                intra_overlap = vis_a & ms_b
                if intra_overlap:
                    violations.append(
                        f"{prefix}{ref_a} ({side}) visible calibration_fit+calibration_uq overlaps "
                        f"{ref_b} ({side}) model_selection on {len(intra_overlap)} physical units (must be 0)"
                    )

    cross_overlap = (strict_train_dev & all_holdout_dev) | (all_train_dev & strict_holdout_dev)
    if cross_overlap:
        violations.append(
            f"{prefix}train and holdout share {len(cross_overlap)} physical development units (must be 0)"
        )
    sealed_overlap = ((strict_train_dev | strict_holdout_dev) & all_sealed) | (
        (all_train_dev | all_holdout_dev) & strict_sealed
    )
    if sealed_overlap:
        violations.append(
            f"{prefix}development and sealed pools share {len(sealed_overlap)} physical units (must be 0)"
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
