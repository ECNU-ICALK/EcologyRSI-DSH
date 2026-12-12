"""Optional, local-only calls to the task's classical forecasting references."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..evaluation.harness import Bench, Evaluation
from ..protocol.baselines import BaselineProfile, baseline_values
from ..protocol.views import SealedAccess
from ..solvers import Genome
from .mcp import Tool, ToolError
from .workspace import LOCAL_STAGE

BASELINES = ("selected_naive", "persistence", "seasonal_naive")
EXPERT_EQUAL_HISTORY = "expert_equal_history"
PRESET_EXPERT_EQUAL_HISTORY = f"preset:{EXPERT_EQUAL_HISTORY}"


def reference_scores(bench: Bench, stage: str, *, sealed: SealedAccess | None = None) -> dict[str, float]:
    """Built-in reference scores on ``stage``, including ``expert_equal_history`` alongside ``expert``."""

    return bench.reference_scores(stage, sealed=sealed)


def _reference(bench: Bench, name: str, *, stage: str = LOCAL_STAGE) -> Evaluation | None:
    if name in (PRESET_EXPERT_EQUAL_HISTORY, EXPERT_EQUAL_HISTORY):
        if "expert" not in bench.task.presets:
            return None
        return bench.evaluate(bench.preset("expert"), stage, equal_history=True)
    if name.startswith("preset:"):
        preset = name.removeprefix("preset:")
        return bench.evaluate(bench.preset(preset), stage) if preset in bench.task.presets else None

    stage_data = bench.stage(stage)
    if name == "selected_naive":
        predictions = stage_data.baseline
    else:
        seasonal = name == "seasonal_naive"
        kinds = {cell.key: "seasonal" if seasonal and cell.horizon <= bench.task.season_steps else "persistence"
                 for cell in stage_data.cells}
        values = baseline_values(stage_data.origins.without_labels(), bench.task, BaselineProfile(kinds, {}, ""))
        predictions = np.stack([values[cell.key] for cell in stage_data.cells])
    return Evaluation(Genome(name), stage_data, predictions, np.zeros(len(stage_data.cells), dtype=int))


def _preset_catalog(bench: Bench) -> list[str]:
    names = [f"preset:{key}" for key in sorted(bench.task.presets)]
    if "expert" in bench.task.presets:
        names.append(PRESET_EXPERT_EQUAL_HISTORY)
    return names


def classical_reference_tool(
    benches: Sequence[Bench],
    *,
    check_open: Callable[[], None],
    extra: Callable[[], dict[str, Any]] | None = None,
) -> Tool:
    """List available references or run one against local origins. Return aggregate metrics only."""

    def call(name: str = "") -> dict[str, Any]:
        check_open()
        tail = extra() if extra is not None else {}
        catalogs = {bench.task.id: [*BASELINES, *_preset_catalog(bench)] for bench in benches}
        if not name:
            return {"stage": LOCAL_STAGE, "methods": catalogs, **tail}
        if not any(name in methods for methods in catalogs.values()):
            raise ToolError("unknown reference method; omit name to list the available methods")
        rows = {}
        for bench in benches:
            check_open()
            evaluation = _reference(bench, name)
            if evaluation is None:
                rows[bench.task.id] = {"status": "unavailable"}
                continue
            rows[bench.task.id] = {
                "status": "ok", "solver": evaluation.genome.solver, "score": evaluation.score(),
                "origins": evaluation.stage.size,
                "cells": {row["cell"]: {"objective": row["objective"], "n": row["n"]} for row in evaluation.cells()},
            }
        fit_scope = f"before:{LOCAL_STAGE}" if name == PRESET_EXPERT_EQUAL_HISTORY else "calibration_fit"
        return {"stage": LOCAL_STAGE, "name": name, "fit_scope": fit_scope, "tasks": rows, **tail}

    return Tool("classical_reference",
                "列出持久、季节朴素、按拟合期选出的朴素基线，以及任务登记的经典方法（含与进化程序等历史截断的 "
                "preset:expert_equal_history）。填 name 可试算一个方法，只返回本地检验期的分数和各格覆盖。"
                "常规预设只在 calibration_fit 拟合。工具不会提交或改动候选。",
                {"type": "object", "properties": {"name": {"type": "string"}}}, call)


__all__ = ["BASELINES", "EXPERT_EQUAL_HISTORY", "PRESET_EXPERT_EQUAL_HISTORY",
           "classical_reference_tool", "reference_scores"]
