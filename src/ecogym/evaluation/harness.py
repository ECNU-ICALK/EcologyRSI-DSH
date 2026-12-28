"""The bench: one task's data, partitions and comparators, ready to score methods.

``Bench.open(task)`` loads the dataset, cuts the partitions, selects the
naive baselines on calibration_fit and fixes the eligible origins of each
stage. ``evaluate(genome, stage)`` fits the genome's solver on
calibration_fit, forecasts the stage's eligible origins (the solver sees no
labels), clips forecasts to the targets' physical bounds and returns an
``Evaluation`` whose errors any cohort subset can be scored from. Fits and
development-stage evaluations are cached by genome digest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.catalog import dataset_spec, load_frame
from ..data.frame import Frame
from ..kernel.canonical import digest
from ..protocol.baselines import BaselineProfile, baseline_values, select_baselines
from ..protocol.origins import blocks, eligible, eligible_cells
from ..protocol.partitions import SEALED_STAGES, Partitions, four_stage
from ..protocol.views import Origins, SealedAccess, open_stage
from ..solvers.base import Genome, SolverContext, SolverError, get_solver
from ..task.spec import Cell, TaskSpec, task_spec
from .scoring import BlockSums, block_sums, cell_objectives, objective, skill

SCALE_FLOOR = 1e-6


@dataclass(frozen=True, slots=True, eq=False)
class StageData:
    """Eligible origins of one stage with labels and naive forecasts, shape (cells, origins)."""

    name: str
    origins: Origins
    cells: tuple[Cell, ...]
    observed: np.ndarray
    baseline: np.ndarray
    blocks: np.ndarray
    scales: np.ndarray
    weights: np.ndarray
    strata: np.ndarray | None = None
    cell_eligible: np.ndarray | None = None

    @property
    def size(self) -> int:
        if hasattr(self.origins, "size"):
            return int(self.origins.size)
        return int(self.observed.shape[1]) if self.observed.ndim >= 2 else 0

    @property
    def time(self) -> np.ndarray:
        return self.origins.time


@dataclass(frozen=True, slots=True, eq=False)
class Evaluation:
    genome: Genome
    stage: StageData
    predicted: np.ndarray
    clipped: np.ndarray
    fit: dict[str, Any] = field(default_factory=dict)
    raw_predicted: np.ndarray | None = None

    @property
    def errors(self) -> np.ndarray:
        return self.predicted - self.stage.observed

    def sums(self, subset: np.ndarray | None = None) -> BlockSums:
        index = slice(None) if subset is None else subset
        stage = self.stage
        raw_cell_elig = getattr(stage, "cell_eligible", None)
        cell_elig = raw_cell_elig[:, index] if raw_cell_elig is not None else None
        return block_sums(
            self.errors[:, index],
            stage.baseline[:, index] - stage.observed[:, index],
            stage.blocks[index],
            stage.scales,
            cell_eligible=cell_elig,
        )

    def score(self, subset: np.ndarray | None = None) -> float:
        return float(objective(self.sums(subset).total(), self.stage.weights)[0])

    def horizon_scores(self, subset: np.ndarray | None = None) -> dict[int, float]:
        """Weighted mean cell objective grouped by forecast horizon."""

        sparse = getattr(self.stage, "cell_eligible", None) is not None
        sums: dict[int, tuple[float, float]] = {}
        for cell, row, weight in zip(self.stage.cells, self.cells(subset), self.stage.weights, strict=True):
            if sparse and (int(row["eligible"]) <= 0 or not math.isfinite(float(row["objective"]))):
                continue
            total, total_weight = sums.get(cell.horizon, (0.0, 0.0))
            sums[cell.horizon] = (total + float(weight) * float(row["objective"]), total_weight + float(weight))
        return {horizon: total / weight for horizon, (total, weight) in sorted(sums.items()) if weight > 0}

    def cells(self, subset: np.ndarray | None = None) -> list[dict[str, Any]]:
        """Per-cell metrics in physical units."""

        index = slice(None) if subset is None else subset
        stage = self.stage
        rows = []
        objectives = cell_objectives(self.sums(subset).total())[:, 0]
        stage_cell_elig = getattr(stage, "cell_eligible", None)
        for position, cell in enumerate(stage.cells):
            error = self.errors[position, index]
            base = (stage.baseline[position, index] - stage.observed[position, index])
            if stage_cell_elig is None:
                eligible_count = int(error.shape[0])
                forecast = np.isfinite(error)
                obj_val = float(objectives[position])
            else:
                elig_mask = stage_cell_elig[position, index] & np.isfinite(base)
                eligible_count = int(elig_mask.sum())
                forecast = elig_mask & np.isfinite(error)
                obj_val = float(objectives[position]) if eligible_count > 0 else float("nan")
            n = int(forecast.sum())
            rmse = float(np.sqrt(np.mean(error[forecast] ** 2))) if n else float("nan")
            base_rmse = float(np.sqrt(np.mean(base[forecast] ** 2))) if n else float("nan")
            rows.append({
                "cell": cell.key,
                "n": n,
                "eligible": eligible_count,
                "rmse": rmse,
                "baseline_rmse": base_rmse,
                "mae": float(np.mean(np.abs(error[forecast]))) if n else float("nan"),
                "bias": float(np.mean(error[forecast])) if n else float("nan"),
                "nrmse": rmse / float(stage.scales[position]),
                "skill": float(skill(np.array(rmse), np.array(base_rmse))) if n else float("nan"),
                "objective": obj_val,
                "clipped": int(self.clipped[position]),
            })
        return rows


class Bench:
    def __init__(self, task: TaskSpec, full: Frame, *, optimization: list[str], dataset_digest: str = "") -> None:
        """``full`` holds every episode; the partition calendar spans ``optimization``."""

        self.task = task
        self.dataset_digest = dataset_digest
        self.partitions: Partitions = four_stage(full, task, optimization)
        self.frame = full.select(task.episodes)
        self.fit_data = open_stage(self.frame, self.partitions, task, "calibration_fit")
        self.baselines: BaselineProfile = select_baselines(self.fit_data, task)
        self.context = SolverContext(task, self.baselines)
        fit_mask = self.partitions.mask(self.frame, "calibration_fit")
        self.scales = {}
        for name in task.target_names:
            values = self.frame.columns[name][fit_mask]
            values = values[np.isfinite(values)]
            std = float(np.sqrt(np.mean((values - values.mean()) ** 2))) if values.size else 0.0
            self.scales[name] = max(SCALE_FLOOR, std) if math.isfinite(std) else SCALE_FLOOR
        self._stages: dict[str, StageData] = {}
        self._fits: dict[str, Any] = {}
        self._evaluations: dict[tuple[str, str], Evaluation] = {}
        self._equal_history_fits: dict[tuple[str, str], Any] = {}
        self._equal_history_evaluations: dict[tuple[str, str], Evaluation] = {}

    @classmethod
    def open(cls, task: str | TaskSpec, *, root: Path | None = None) -> Bench:
        spec = task if isinstance(task, TaskSpec) else task_spec(task)
        dataset = dataset_spec(spec.dataset)
        full = load_frame(dataset, root=root)
        non_external = [name for name in full.episode_ids if not dataset.is_external(name)]
        # Exclude episodes lacking observations for any required target of this task card
        # (e.g. mixed-schema panels where a subset of sites omits a target sensor) from the
        # four_stage optimization calendar, while still allowing 2-target cards to open all sites.
        target_eligible = [
            name
            for name in non_external
            if all(
                target in full.columns and bool(np.any(np.isfinite(full.columns[target][full.episode_rows(name)])))
                for target in spec.target_names
            )
        ]
        optimization = target_eligible or non_external
        return cls(spec, full, optimization=optimization, dataset_digest=dataset.digest)

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "task": self.task.digest,
            "dataset": self.dataset_digest,
            "frame": self.frame.digest,
            "partitions": self.partitions.digest,
            "baselines": self.baselines.digest,
        }

    @property
    def digest(self) -> str:
        return digest(self.identity)

    def genome(self, body: dict[str, Any]) -> Genome:
        return Genome.from_dict(body, self.task)

    def preset(self, name: str) -> Genome:
        try:
            body = self.task.presets[name]
        except KeyError:
            raise KeyError(f"task {self.task.id} has no preset {name}; presets: {sorted(self.task.presets)}") from None
        return self.genome({"solver": body["solver"], "params": body.get("params", {})})

    def stage(self, name: str, *, sealed: SealedAccess | None = None) -> StageData:
        if name in self._stages:
            return self._stages[name]
        opened = open_stage(self.frame, self.partitions, self.task, name, sealed=sealed)
        if self.task.protocol.min_history_finite is not None:
            raw_cell_elig = eligible_cells(opened, self.task)
            mask = np.any(raw_cell_elig, axis=0) if raw_cell_elig.shape[0] > 0 else np.ones(opened.size, dtype=bool)
        else:
            raw_cell_elig = None
            mask = eligible(opened, self.task)
        origins = opened.take(mask)
        cells = self.task.cells
        observed = np.stack([origins.label(cell.target, cell.horizon) for cell in cells])
        naive = baseline_values(origins, self.task, self.baselines)
        baseline = np.stack([naive[cell.key] for cell in cells])
        cell_eligible = (
            raw_cell_elig[:, mask] & np.isfinite(observed) & np.isfinite(baseline)
            if raw_cell_elig is not None
            else None
        )
        strata: np.ndarray | None = None
        if self.task.strata_column and self.task.strata_column in self.frame.columns:
            strata = np.stack([
                origins.audit(self.task.strata_column, h=cell.horizon, mode=self.task.strata_mode)
                for cell in cells
            ])
        data = StageData(
            name=name,
            origins=origins,
            cells=cells,
            observed=observed,
            baseline=baseline,
            blocks=blocks(origins.time, self.task.block_steps),
            scales=np.array([self.scales[cell.target] for cell in cells]),
            weights=np.array([self.task.cell_weight(cell) for cell in cells]),
            strata=strata,
            cell_eligible=cell_eligible,
        )
        if name not in SEALED_STAGES:
            self._stages[name] = data
        return data

    def fit_data_before(self, stage: str) -> Origins:
        """Every row before ``stage`` starts: the exact visible history cutoff an evolved program fits on."""

        if stage not in self.partitions.intervals:
            raise KeyError(f"unknown stage {stage}")
        mask = np.zeros(len(self.frame), dtype=bool)
        for episode, (start, _end) in self.partitions.intervals[stage].items():
            code = self.frame.episode_code(episode)
            mask |= (self.frame.episode == code) & (self.frame.time < start)
        return Origins(
            self.frame,
            np.flatnonzero(mask),
            stage=f"before:{stage}",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=self.task.known_future_roles,
            target_names=self.task.target_names,
            strata_column=self.task.strata_column,
        )

    def fitted(self, genome: Genome) -> Any:
        if genome.digest not in self._fits:
            spec = get_solver(genome.solver)
            self._fits[genome.digest] = spec.fit(self.fit_data, self.context, genome.params)
        return self._fits[genome.digest]

    def fitted_before(self, genome: Genome, stage: str) -> Any:
        """Fit ``genome`` on all rows strictly before ``stage`` starts (equal history to evolved programs)."""

        key = (genome.digest, stage)
        if stage not in SEALED_STAGES and key in self._equal_history_fits:
            return self._equal_history_fits[key]
        spec = get_solver(genome.solver)
        state = spec.fit(self.fit_data_before(stage), self.context, genome.params)
        if stage not in SEALED_STAGES:
            self._equal_history_fits[key] = state
        return state

    def evaluate(
        self,
        genome: Genome,
        stage: str,
        *,
        sealed: SealedAccess | None = None,
        equal_history: bool = False,
    ) -> Evaluation:
        key = (genome.digest, stage)
        cache = self._equal_history_evaluations if equal_history else self._evaluations
        if key in cache:
            return cache[key]
        data = self.stage(stage, sealed=sealed)
        spec = get_solver(genome.solver)
        state = self.fitted_before(genome, stage) if equal_history else self.fitted(genome)
        forecasts = spec.predict(state, data.origins.without_labels(), self.context)
        rows = []
        raw_rows = []
        clipped = []
        for cell in data.cells:
            values = np.asarray(forecasts.get(cell.key, np.full(data.size, np.nan)), dtype=np.float64)
            if values.shape != (data.size,):
                raise SolverError(
                    f"{genome.solver} returned {values.shape} forecasts for {cell.key}, expected {data.size}"
                )
            target = self.task.target(cell.target)
            low = -np.inf if target.lo is None else target.lo
            high = np.inf if target.hi is None else target.hi
            bounded = np.where(np.isfinite(values), np.clip(values, low, high), np.nan)
            clipped.append(int(np.sum(np.isfinite(values) & (bounded != values))))
            raw_rows.append(values)
            rows.append(bounded)
        describe = spec.describe_fit(state) if spec.describe_fit else {}
        evaluation = Evaluation(
            genome, data, np.stack(rows), np.array(clipped), describe, raw_predicted=np.stack(raw_rows)
        )
        if stage not in SEALED_STAGES:
            cache[key] = evaluation
        return evaluation

    def reference_scores(self, stage: str, *, sealed: SealedAccess | None = None) -> dict[str, float]:
        """Built-in reference scores on ``stage``: ``naive`` (= 0), each task preset fitted on
        ``calibration_fit``, plus ``expert_equal_history`` fitted on all rows strictly before ``stage`` starts."""

        scores: dict[str, float] = {"naive": 0.0}
        for name in sorted(self.task.presets):
            scores[name] = self.evaluate(self.preset(name), stage, sealed=sealed).score()
        if "expert" in self.task.presets:
            scores["expert_equal_history"] = self.evaluate(
                self.preset("expert"), stage, sealed=sealed, equal_history=True
            ).score()
        return scores

    def evaluate_strata(
        self,
        evaluation: Evaluation,
        *,
        strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
        labels: Mapping[Any, str] | None = None,
    ) -> dict[str, Any]:
        """Score ``evaluation`` per stratum (defaulting to ``evaluation.stage.strata``)."""

        from .probes import evaluate_strata as _evaluate_strata

        return _evaluate_strata(evaluation, strata=strata, labels=labels)

    def evaluate_diagnostics(
        self,
        evaluation: Evaluation,
        *,
        specs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        subset: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run registered post-prediction diagnostics declared on the task or ``specs``."""

        from .probes import evaluate_diagnostics as _evaluate_diagnostics

        eff_specs = self.task.diagnostics if specs is None else specs
        return _evaluate_diagnostics(evaluation, eff_specs, subset=subset)

    def run_counterfactual_probe(
        self,
        target: Genome | Any,
        stage: str,
        *,
        probes: Sequence[Mapping[str, Any]] | None = None,
        equal_history: bool = False,
        sealed: SealedAccess | None = None,
        sample_size: int | None = 64,
        clip_predictions: bool = True,
    ) -> dict[str, Any]:
        """Run counterfactual monotonicity probes on a ``Genome``, solver pair, callable, or ``Predictor``."""

        from .probes import run_counterfactual_probe as _run_probe

        data = self.stage(stage, sealed=sealed)
        fit_origins = self.fit_data_before(stage) if equal_history else self.fit_data
        if isinstance(target, Genome):
            spec = get_solver(target.solver)
            state = self.fitted_before(target, stage) if equal_history else self.fitted(target)
            predictor: Any = (spec, state)
        else:
            predictor = target
        return _run_probe(
            predictor,
            data.origins.without_labels(),
            self.context,
            probes=probes,
            fit_origins=fit_origins,
            sample_size=sample_size,
            clip_predictions=clip_predictions,
        )

    def _resolve_perturbed_future_target(
        self,
        target: Genome | Any,
        stage: str,
        *,
        full_evaluation: Evaluation | None,
        equal_history: bool,
        sealed: SealedAccess | None,
    ) -> tuple[StageData, Any, Evaluation | None, Genome | None]:
        data = self.stage(stage, sealed=sealed)
        eff_full = full_evaluation
        genome: Genome | None = None
        if isinstance(target, Genome):
            genome = target
            spec = get_solver(target.solver)
            state = self.fitted_before(target, stage) if equal_history else self.fitted(target)
            predictor: Any = (spec, state)
            if eff_full is None:
                eff_full = self.evaluate(target, stage, sealed=sealed, equal_history=equal_history)
        else:
            predictor = target
        return data, predictor, eff_full, genome

    def evaluate_stale_future(
        self,
        target: Genome | Any,
        stage: str,
        *,
        full_evaluation: Evaluation | None = None,
        baseline_evaluation: Evaluation | None = None,
        stale_roles: Sequence[str] = ("action",),
        stale_columns: Sequence[str] | None = None,
        strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
        labels: Mapping[Any, str] | None = None,
        equal_history: bool = False,
        sealed: SealedAccess | None = None,
    ) -> dict[str, Any]:
        """Run the stale-future stress test on a ``Genome``, solver pair, callable, or ``Predictor``."""

        from .probes import evaluate_stale_future as _evaluate_stale

        data, predictor, eff_full, genome = self._resolve_perturbed_future_target(
            target, stage, full_evaluation=full_evaluation, equal_history=equal_history, sealed=sealed
        )
        return _evaluate_stale(
            predictor,
            data,
            self.context,
            full_evaluation=eff_full,
            baseline_evaluation=baseline_evaluation,
            stale_roles=stale_roles,
            stale_columns=stale_columns,
            strata=strata,
            labels=labels,
            genome=genome,
        )

    def evaluate_future_ablation(
        self,
        target: Genome | Any,
        stage: str,
        override: Any,
        *,
        full_evaluation: Evaluation | None = None,
        baseline_evaluation: Evaluation | None = None,
        strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
        labels: Mapping[Any, str] | None = None,
        ablation_name: str = "ablated",
        equal_history: bool = False,
        sealed: SealedAccess | None = None,
    ) -> dict[str, Any]:
        """Run a generic known-future ablation stress test via ``Origins.with_future_override``."""

        from .probes import evaluate_future_ablation as _evaluate_ablation

        data, predictor, eff_full, genome = self._resolve_perturbed_future_target(
            target, stage, full_evaluation=full_evaluation, equal_history=equal_history, sealed=sealed
        )
        return _evaluate_ablation(
            predictor,
            data,
            self.context,
            override,
            full_evaluation=eff_full,
            baseline_evaluation=baseline_evaluation,
            strata=strata,
            labels=labels,
            genome=genome,
            ablation_name=ablation_name,
        )


def reference_scores(bench: Bench, stage: str, *, sealed: SealedAccess | None = None) -> dict[str, float]:
    """Built-in reference scores on ``stage``, including ``expert_equal_history`` alongside ``expert``."""

    return bench.reference_scores(stage, sealed=sealed)


__all__ = ["Bench", "Evaluation", "StageData", "reference_scores"]
