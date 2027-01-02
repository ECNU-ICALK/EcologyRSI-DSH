"""The agent's workspace for one episode: the task contract and only the visible data.

Visible data are the task episode's rows before the scored stage starts
(model_selection): calibration_fit, calibration_uq and the gaps between them,
restricted to the targets and the input columns the task admits. Nothing from
other episodes, the scored stage or the sealed stages is written. The local
check (``evaluate_local``) fits on the rows before calibration_uq and streams
calibration_uq, exactly as the judge streams the scored stage.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import shutil
import stat
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation.harness import Bench
from ..harness.modules import module_summary_markdown
from ..kernel import clock
from ..kernel.canonical import finite_float
from ..kernel.fs import CopyError, copy_regular_tree
from .judge import (
    Limits,
    episode_of,
    extract_future_tensor,
    future_columns,
    iso,
    predictor_spec,
    reference_scores,
    steps_per_day,
    visible_columns,
)

SCORED_STAGE = "model_selection"
LOCAL_STAGE = "calibration_uq"
UNIT_LABELS = {"degC": "°C", "percent": "%"}
_BACKUP_SKIP_DIRS = {"__pycache__", ".git", "tmp", ".ipynb_checkpoints"}
_WEAK_START_FLOOR = 0.05


def _make_tree_writable(path: Path) -> None:
    """Restore owner read/write/traverse bits on a read-only tree so it can be replaced or removed cleanly."""

    if path.is_symlink() or not path.exists():
        return
    if path.is_file():
        with contextlib.suppress(OSError):
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        with contextlib.suppress(OSError):
            os.chmod(dirpath, 0o700)
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fpath, 0o600)


def _make_tree_readonly(path: Path) -> None:
    """Apply read-only permissions (0o444 files, 0o555 directories) bottom-up on a backup directory."""

    for dirpath, dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fpath, 0o444)
        if not Path(dirpath).is_symlink():
            with contextlib.suppress(OSError):
                os.chmod(dirpath, 0o555)


def _skip_backup_file(name: str) -> bool:
    return name.startswith((".", "_ecogym")) or name.endswith(".pyc") or name == "stderr.log"


def provision_start_backup(work_dir: Path, start_program: Path | None = None) -> Path | None:
    """Copy the starting template into read-only ``notes/start_backup/`` (outside ``submission/``)."""

    src = start_program if (start_program is not None and start_program.is_dir()) else (work_dir / "submission")
    if src.is_symlink() or not src.is_dir() or not (src / "predictor.py").is_file():
        return None
    notes_dir = work_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = notes_dir / "start_backup"
    if backup_dir.is_symlink() or (backup_dir.exists() and not backup_dir.is_dir()):
        backup_dir.unlink()
    elif backup_dir.exists():
        _make_tree_writable(backup_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
    backup_dir.mkdir(parents=True, exist_ok=True)
    try:
        copy_regular_tree(
            src,
            backup_dir,
            max_files=300,
            max_bytes=20_000_000,
            skip_dirs=_BACKUP_SKIP_DIRS,
            skip_file=_skip_backup_file,
        )
    except CopyError:
        _make_tree_writable(backup_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
        return None
    _make_tree_readonly(backup_dir)
    return backup_dir


def boundaries(bench: Bench) -> dict[str, Any]:
    episode = episode_of(bench)
    step = bench.frame.step
    intervals = {stage: bench.partitions.intervals[stage][episode] for stage in bench.partitions.intervals}
    rows = bench.frame.episode_rows(episode)
    first = int(bench.frame.time[rows][0])
    visible_end = intervals[SCORED_STAGE][0]
    local_start, local_end = intervals[LOCAL_STAGE]
    scored_start, scored_end = intervals[SCORED_STAGE]
    per_day = steps_per_day(step)
    stamp = lambda value: iso(np.array([value]), step)[0]  # noqa: E731
    return {
        "episode": episode,
        "visible": [stamp(first), stamp(visible_end)],
        "local_fit_end": stamp(local_start),
        "local_check": [stamp(local_start), stamp(local_end)],
        "scored": [stamp(scored_start), stamp(scored_end)],
        "scored_days": round((scored_end - scored_start) / per_day, 1),
        "visible_end_step": visible_end,
    }


def _autocorr(series: np.ndarray, lag: int) -> float | None:
    if lag <= 0 or lag >= series.size:
        return None
    a, b = series[:-lag], series[lag:]
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 8:
        return None
    x, y = a[mask], b[mask]
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _extract_failed_probe_items(probes: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(probes, Mapping):
        return []
    raw_failed = probes.get("failed_probes")
    if isinstance(raw_failed, (list, tuple)) and raw_failed:
        return [dict(item) for item in raw_failed if isinstance(item, Mapping)]
    raw_all = probes.get("probes")
    if isinstance(raw_all, (list, tuple)):
        out: list[dict[str, Any]] = []
        for item in raw_all:
            if not isinstance(item, Mapping) or item.get("status") != "failed":
                continue
            col = str(item.get("column") or "")
            tgt = str(item.get("target") or "")
            pms = finite_float(item.get("past_missing_share"))
            act_med = finite_float(item.get("active_median_delta"))
            hint = str(item.get("diagnostic_hint") or "").strip()
            failed_horizons: list[int] = []
            raw_h = item.get("horizons")
            if isinstance(raw_h, Mapping):
                for hk, hrep in raw_h.items():
                    if isinstance(hrep, Mapping) and int(hrep.get("n") or 0) > 0 and hrep.get("passed") is False:
                        with contextlib.suppress(TypeError, ValueError):
                            failed_horizons.append(int(hk))
                failed_horizons.sort()
            out.append({
                "name": str(item.get("name") or f"{col}->{tgt}"),
                "relation": f"{col} -> {tgt}" if (col or tgt) else str(item.get("name") or ""),
                "expected_sign": item.get("expected_sign"),
                "observed_sign": item.get("observed_sign"),
                "compliance_rate": item.get("compliance_rate"),
                "median_delta": item.get("median_delta"),
                **({"active_median_delta": round(act_med, 5)} if act_med is not None else {}),
                **({"past_missing_share": round(pms, 4)} if pms is not None else {}),
                **({"diagnostic_hint": hint[:320]} if hint else {}),
                **({"failed_horizons": failed_horizons} if failed_horizons else {}),
                "reason": item.get("reason"),
            })
        return out
    return []


def _extract_probe_diagnostic_hints(probes: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Extract factual data-telemetry probe diagnostics (e.g., ``past_missing_share`` & ``diagnostic_hint``)."""

    if not isinstance(probes, Mapping):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(probe_name: str, pms_val: float | None, hint_text: str) -> None:
        hint_clean = hint_text.strip()[:320]
        if not hint_clean and pms_val is not None and pms_val >= 0.25:
            hint_clean = f"past_missing_share={pms_val:.1%} on valid probe origins"
        if not hint_clean:
            return
        key = (probe_name, hint_clean)
        if key in seen or len(out) >= 6:
            return
        seen.add(key)
        out.append({
            "probe": probe_name,
            **({"past_missing_share": round(pms_val, 4)} if pms_val is not None else {}),
            "diagnostic_hint": hint_clean,
        })

    raw_hints = probes.get("probe_diagnostic_hints")
    if isinstance(raw_hints, (list, tuple)):
        for item in raw_hints:
            if not isinstance(item, Mapping):
                continue
            pname = str(item.get("probe") or item.get("name") or "").strip()
            pms = finite_float(item.get("past_missing_share"))
            hint = str(item.get("diagnostic_hint") or "").strip()
            if pname or hint:
                _add(pname, pms, hint)

    for seq_key in ("failed_probes", "probes"):
        raw_seq = probes.get(seq_key)
        if not isinstance(raw_seq, (list, tuple)):
            continue
        for item in raw_seq:
            if not isinstance(item, Mapping):
                continue
            col = str(item.get("column") or "")
            tgt = str(item.get("target") or "")
            pname = str(item.get("name") or item.get("relation") or (f"{col}->{tgt}" if (col or tgt) else "")).strip()
            pms = finite_float(item.get("past_missing_share"))
            hint = str(item.get("diagnostic_hint") or "").strip()
            if hint or (pms is not None and pms >= 0.25):
                _add(pname, pms, hint)
    return out


def _json_sanitize(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None so ``allow_nan=False`` never fails."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.floating):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    return value


def _resolve_profile_probe_bar(
    target_probe_bar: float | None = None,
    min_probe_pass_rate: float | None = None,
) -> float | None:
    min_val = finite_float(min_probe_pass_rate)
    tgt_val = finite_float(target_probe_bar)
    eff_min = min(1.0, min_val) if (min_val is not None and min_val > 0.0) else None
    eff_tgt = min(1.0, tgt_val) if (tgt_val is not None and tgt_val > 0.0) else None
    if eff_tgt is not None and eff_min is not None:
        return max(eff_tgt, eff_min)
    return eff_tgt if eff_tgt is not None else eff_min


def _render_start_probes_section(
    probes: Mapping[str, Any] | None,
    *,
    target_probe_bar: float | None = None,
    min_probe_pass_rate: float | None = None,
) -> list[str]:
    if not isinstance(probes, Mapping):
        return []
    summary = probes.get("summary") if isinstance(probes.get("summary"), Mapping) else probes
    pr = finite_float(summary.get("pass_rate"))
    passed = summary.get("passed")
    evaluated = summary.get("evaluated")
    if evaluated is None and isinstance(passed, int) and isinstance(summary.get("failed"), int):
        evaluated = int(passed) + int(summary["failed"])
    failed_items = _extract_failed_probe_items(probes)
    if pr is None and not failed_items and not evaluated:
        return []
    status = str(probes.get("status") or summary.get("status") or "").strip()
    pr_txt = f"{pr:.1%}" if pr is not None else "–"
    count_txt = (
        f"{int(passed)}/{int(evaluated)} ({pr_txt})"
        if (isinstance(passed, (int, float)) and isinstance(evaluated, (int, float)) and int(evaluated) > 0)
        else pr_txt
    )
    status_suffix = f"，状态 `{status}`" if status else ""
    lines = [
        "",
        f"## 起始模板反事实探针诊断（通过率 {count_txt}{status_suffix}）",
        "",
    ]
    eff_bar = _resolve_profile_probe_bar(target_probe_bar, min_probe_pass_rate)
    if eff_bar is not None and pr is not None:
        if pr + 1e-9 < eff_bar:
            gap = eff_bar - pr
            lines.append(
                f"- **目标门槛缺口**：当前起始模板探针通过率 `{pr:.1%}` 低于目标门槛 `{eff_bar:.1%}`"
                f"（缺口 `-{gap:.1%}`）；优先修复以下失败探针以达标。"
            )
        else:
            lines.append(
                f"- **目标门槛状态**：当前起始模板探针通过率 `{pr:.1%}` 已达目标门槛 `{eff_bar:.1%}`；"
                "迭代时请保持因果控制方向不退步。"
            )
    if failed_items:
        lines.append(
            f"- **未通过探针（共 {len(failed_items)} 项，修改代码前请优先排查这些因果方向/响应缺陷）**："
        )
        for item in failed_items:
            name = str(item.get("name") or item.get("relation") or "").strip()
            rel = str(item.get("relation") or "").strip()
            exp_s = item.get("expected_sign")
            obs_s = item.get("observed_sign")
            exp_txt = f"{int(exp_s):+d}" if isinstance(exp_s, int) and not isinstance(exp_s, bool) else "?"
            obs_txt = f"{int(obs_s):+d}" if isinstance(obs_s, int) and not isinstance(obs_s, bool) else "NaN"
            extras: list[str] = []
            comp = finite_float(item.get("compliance_rate"))
            if comp is not None:
                extras.append(f"合规率 {comp:.0%}")
            act_med = finite_float(item.get("active_median_delta"))
            med = act_med if act_med is not None else finite_float(item.get("median_delta"))
            if med is not None:
                extras.append(f"中位Δ={med:+.4g}")
            fh = item.get("failed_horizons")
            if isinstance(fh, list) and fh:
                extras.append("失败步 h=" + ",".join(str(x) for x in fh[:6]))
            reason = str(item.get("reason") or "").strip()
            if reason and reason != "ok":
                extras.append(reason)
            pms_item = finite_float(item.get("past_missing_share"))
            if pms_item is not None and pms_item >= 0.25:
                extras.append(f"past缺失 {pms_item:.0%}")
            rel_txt = f"（{rel}）" if (rel and rel != name) else ""
            extra_txt = ("；" + " / ".join(extras)) if extras else ""
            lines.append(f"  - `{name}`{rel_txt}：期望符号 `{exp_txt}`，实测 `{obs_txt}`{extra_txt}")
    else:
        lines.append("- 当前起始模板在本地反事实探针上未检出失败项；迭代时请保持物理控制方向不退步。")
    diag_hints = _extract_probe_diagnostic_hints(probes)
    if diag_hints:
        lines.append("- **探针数据观测诊断（仅可见期事实统计）**：")
        for dh in diag_hints:
            p_label = f"`{dh['probe']}`" if dh.get("probe") else "探针"
            pms_dh = finite_float(dh.get("past_missing_share"))
            pms_txt = f"（past缺失 `{pms_dh:.1%}`）" if pms_dh is not None else ""
            lines.append(f"  - {p_label}{pms_txt}：{dh['diagnostic_hint']}")
    return lines


def data_profile(
    bench: Bench,
    bounds: dict[str, Any],
    columns: list[str],
    values: list[np.ndarray],
    *,
    start_report: dict[str, Any] | None = None,
    start_probes: Mapping[str, Any] | None = None,
    target_probe_bar: float | None = None,
    min_probe_pass_rate: float | None = None,
) -> str:
    """Precomputed visible-data statistics and starting-template local diagnostics (zero hidden data)."""

    task = bench.task
    season = int(task.season_steps)
    lines = [
        "# 预计算数据与基线画像（仅可见期）",
        "",
        f"自动生成于回合启动前（共 {values[0].size if values else 0} 行，"
        f"步长 `{bench.frame.step}`，季节周期 `{season}` 步；"
        f"本地检验 `{bounds['local_check'][0]}` → `{bounds['local_check'][1]}`）。"
        "可直接据此跳过基础探索，优先切入建模与特征工程。",
        "",
        "## 列分布与自相关（仅可见数据）",
        "",
        "| 列 | 角色 | 有效率 | 均值 | 标准差 | P5 / P50 / P95 | Lag-1 自相关 | 季节 Lag 自相关 |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for name, arr in zip(columns, values, strict=True):
        finite = arr[np.isfinite(arr)]
        rate = float(finite.size / arr.size) if arr.size else 0.0
        spec = bench.frame.specs[name]
        role = f"{spec.role}*" if name in task.target_names else spec.role
        if finite.size == 0:
            lines.append(f"| `{name}` | {role} | 0% | – | – | – | – | – |")
            continue
        p5, p50, p95 = (float(v) for v in np.percentile(finite, [5, 50, 95]))
        ac1 = _autocorr(arr, 1) if name in task.target_names else None
        acs = _autocorr(arr, season) if name in task.target_names and season > 1 else None
        ac1_s = f"{ac1:+.3f}" if ac1 is not None else "–"
        acs_s = f"{acs:+.3f}" if acs is not None else "–"
        lines.append(
            f"| `{name}` | {role} | {rate:.0%} | {float(np.mean(finite)):.3g} | "
            f"{float(np.std(finite)):.3g} | {p5:.3g} / {p50:.3g} / {p95:.3g} | {ac1_s} | {acs_s} |"
        )
    cum_cols = [
        name for name in columns
        if name not in task.target_names and (name.startswith("cumulative_") or name.startswith("cum_"))
    ]
    if cum_cols:
        joined = "、".join(f"`{name}`" for name in cum_cols)
        lines += [
            "",
            f"> **累计量漂移警示**：非目标列 {joined} 为单调递增累计量，在本地检验期与隐藏期之间存在系统性量级漂移；"
            "直接将原始累计值放入回归或树特征极易在隐藏期失真，如需使用请先做步间或日内差分。",
        ]
    if start_report and start_report.get("cells"):
        cells = [
            cell for cell in start_report["cells"]
            if finite_float(cell.get("skill")) is not None
        ]
        score = finite_float(start_report.get("score"))
        score_s = f"{score:+.4f}" if score is not None else "–"
        lines += [
            "",
            f"## 起始模板本地检验短板与全格明细（总分 {score_s}，状态 `{start_report.get('status')}`）",
            "",
            "以下为宿主在回合开始前预计算的完整 `evaluate_local` 基准结果（JSON 见 `data/start_eval.json`），"
            "**无需在修改代码前空跑 `evaluate_local`**。",
            "",
        ]
        by_h: dict[int, list[float]] = {}
        for cell in cells:
            _, _, hz = str(cell.get("cell", "")).partition("@")
            if hz.isdigit():
                by_h.setdefault(int(hz), []).append(float(cell["skill"]))
        if by_h:
            h_parts = [f"h={h}: `{sum(vals) / len(vals):+.4f}`" for h, vals in sorted(by_h.items())]
            lines.append("- **分时距均值**：" + " · ".join(h_parts))
        ordered_cells = sorted(cells, key=lambda item: float(item["skill"]))
        if ordered_cells:
            lines += [
                "- **全格本地技能明细（由低到高；本地检验期较短，请结合多窗验证判断）**：",
                "",
                "| 计分格（由低到高） | 技能 | RMSE | 基线 RMSE | 样本数 |",
                "|---|---:|---:|---:|---:|",
            ]
            for cell in ordered_cells:
                rmse = finite_float(cell.get("rmse"))
                base_rmse = finite_float(cell.get("baseline_rmse"))
                rmse_s = f"{rmse:.4g}" if rmse is not None else "–"
                base_s = f"{base_rmse:.4g}" if base_rmse is not None else "–"
                lines.append(
                    f"| `{cell['cell']}` | `{float(cell['skill']):+.4f}` | "
                    f"{rmse_s} | {base_s} | "
                    f"{cell.get('n', '–')} |"
                )
    eff_probes = (
        start_probes
        if isinstance(start_probes, Mapping)
        else (
            start_report.get("probes")
            if isinstance(start_report, Mapping) and isinstance(start_report.get("probes"), Mapping)
            else None
        )
    )
    lines.extend(
        _render_start_probes_section(
            eff_probes,
            target_probe_bar=target_probe_bar,
            min_probe_pass_rate=min_probe_pass_rate,
        )
    )
    return "\n".join(lines) + "\n"


def export_visible(bench: Bench, data_dir: Path, *, expert: str = "",
                   start_report: dict[str, Any] | None = None,
                   start_probes: Mapping[str, Any] | None = None,
                   target_probe_bar: float | None = None,
                   min_probe_pass_rate: float | None = None,
                   model_context: Any | None = None) -> dict[str, Any]:
    """Write the visible data, its documentation, precomputed profile, and (if any) expert guidance."""

    data_dir.mkdir(parents=True, exist_ok=True)
    if expert.strip():
        (data_dir / "expert.md").write_text(expert.strip() + "\n", encoding="utf-8")
    bounds = boundaries(bench)
    rows = bench.frame.episode_rows(bounds["episode"])
    times = bench.frame.time[rows]
    keep = times < bounds["visible_end_step"]
    columns = visible_columns(bench)
    stamps = iso(times[keep], bench.frame.step)
    values = [bench.frame.columns[name][rows][keep] for name in columns]
    with (data_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", *columns])
        for index, stamp in enumerate(stamps):
            cells = (f"{column[index]:.6g}" if np.isfinite(column[index]) else "" for column in values)
            writer.writerow([stamp, *cells])
    has_segment_id = False
    raw_seg = getattr(bench.frame, "segment_id", None)
    if raw_seg is not None:
        vis_seg = np.asarray(raw_seg[rows][keep], dtype=np.int64)
        np.save(data_dir / "segment_id.npy", vis_seg)
        has_segment_id = True
    task = bench.task
    with (data_dir / "columns.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "label", "role", "unit", "target", "valid_min", "valid_max", "max_fill_age_steps"])
        for name in columns:
            spec = bench.frame.specs[name]
            writer.writerow([name, spec.label, spec.role, spec.unit, name in task.target_names,
                             "" if spec.valid_min is None else spec.valid_min,
                             "" if spec.valid_max is None else spec.valid_max,
                             task.fill_age.get(spec.role, "")])
    fcols = future_columns(bench)
    if fcols:
        future_values = extract_future_tensor(bench, bounds["episode"], keep, bounds["visible_end_step"], fcols)
        with (data_dir / "future_known.npz").open("wb") as fstream:
            np.savez_compressed(
                fstream,
                time=np.array(stamps, dtype=str),
                step_time=times[keep].astype(np.int64),
                columns=np.array(fcols, dtype=str),
                horizons=np.arange(1, task.max_horizon + 1, dtype=np.int64),
                values=future_values,
            )
    # ``data/spec.json`` embeds the exact ``predictor_spec(bench)`` dict passed by the judge to
    # ``Predictor(spec)``, plus workspace-only reference metadata keys (``local_fit_end``,
    # ``history_scope``, ``target_weights``, and ``min_history_finite`` when configured) that
    # are NOT supplied to ``Predictor(spec)`` at judge time.
    min_hist_finite = getattr(getattr(task, "protocol", None), "min_history_finite", None)
    spec = {
        **predictor_spec(bench),
        "local_fit_end": bounds["local_fit_end"],
        "history_scope": task.history_scope,
        "target_weights": {target.name: float(target.weight) for target in task.targets},
        **({"min_history_finite": int(min_hist_finite)} if min_hist_finite is not None else {}),
    }
    (data_dir / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    background = [f"# 背景资料（任务提供）\n\n{task.notes.strip()}" if task.notes.strip() else "# 背景资料（任务提供）"]
    if task.knowledge.strip():
        background.append(task.knowledge.strip())
    (data_dir / "background.md").write_text("\n\n".join(background) + "\n", encoding="utf-8")
    coverage = {name: round(float(np.isfinite(column).mean()), 3) for name, column in zip(columns, values, strict=True)}
    readme = _data_readme(
        bench,
        bounds,
        int(keep.sum()),
        coverage,
        expert=bool(expert.strip()),
        future_cols=fcols,
        has_segment_id=has_segment_id,
    )
    (data_dir / "README.md").write_text(readme, encoding="utf-8")
    eff_start_probes = (
        start_probes
        if isinstance(start_probes, Mapping)
        else (
            start_report.get("probes")
            if isinstance(start_report, Mapping) and isinstance(start_report.get("probes"), Mapping)
            else None
        )
    )
    profile_text = data_profile(
        bench,
        bounds,
        list(columns),
        values,
        start_report=start_report,
        start_probes=eff_start_probes,
        target_probe_bar=target_probe_bar,
        min_probe_pass_rate=min_probe_pass_rate,
    )
    (data_dir / "profile.md").write_text(profile_text, encoding="utf-8")
    if start_report is not None:
        cells_map = {
            str(cell["cell"]): {
                "skill": finite_float(cell.get("skill"), 4),
                "rmse": finite_float(cell.get("rmse"), 6),
                "baseline_rmse": finite_float(cell.get("baseline_rmse"), 6),
                "n": int(cell.get("n", 0)),
            }
            for cell in (start_report.get("cells") or ())
            if finite_float(cell.get("skill")) is not None
        }
        raw_interval = start_report.get("interval") or []
        clean_interval = [finite_float(v, 4) for v in raw_interval]
        valid_interval = len(clean_interval) == 2 and all(v is not None for v in clean_interval)
        start_eval = {
            "status": start_report.get("status"),
            "score": finite_float(start_report.get("score"), 4),
            "interval": clean_interval if valid_interval else [],
            "coverage": finite_float(start_report.get("coverage", 0.0), 3),
            "fit_seconds": finite_float(start_report.get("fit_seconds"), 3),
            "seconds": finite_float(start_report.get("seconds"), 3),
            "cells": cells_map,
            **({"probes": _json_sanitize(eff_start_probes)} if isinstance(eff_start_probes, Mapping) else {}),
        }
        (data_dir / "start_eval.json").write_text(
            json.dumps(start_eval, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    summary: dict[str, Any] = {
        "rows": int(keep.sum()),
        "columns": list(columns),
        "boundaries": bounds,
        "expert": bool(expert.strip()),
    }
    if fcols:
        summary["future_columns"] = list(fcols)
    if has_segment_id:
        summary["has_segment_id"] = True
    return summary


def _data_readme(bench: Bench, bounds: dict[str, Any], rows: int, coverage: dict[str, float], *,
                 expert: bool = False, future_cols: tuple[str, ...] = (),
                 has_segment_id: bool = False) -> str:
    frame = bench.frame
    future_line = (
        [
            f"- `future_known.npz`：可见期已知未来协变量张量 `(T={rows}, max_h={bench.task.max_horizon}, "
            f"C={len(future_cols)})`（列：{', '.join(f'`{c}`' for c in future_cols)}）；"
            "任何 `t + h` 触及或超过可见期边界的条目均严格掩蔽为 `NaN`。"
        ]
        if future_cols
        else []
    )
    segment_line = (
        [
            f"- `segment_id.npy`：与 `history.csv` 行一一对齐的一维 `int64` 分段标识数组（长度 {rows}，"
            "`< 0` 表示分段隔离边界；`ecotk.backtest` 自动读取该文件防止跨分段泄漏）。"
        ]
        if has_segment_id
        else []
    )
    lines = [
        "# 可见数据",
        "",
        f"- `history.csv`：{rows} 行，时间步长 {frame.step}，"
        f"从 {bounds['visible'][0]} 到 {bounds['visible'][1]}（不含）。"
        "每个时间步一行，缺失值为空。",
        *segment_line,
        *future_line,
        "- `columns.csv`：每列的含义、角色、单位、有效范围，以及读数保持可用的最长步数（用于前向填充）。",
        "- `spec.json`：包含裁判传给 `Predictor(spec)` 的全部字段，另附最多 4 个仅限工作区参考的元信息键"
        "（`local_fit_end`、`history_scope`、`target_weights`，以及配置时的 `min_history_finite`；"
        "裁判运行时传给 `Predictor(spec)` 的字典不含这些仅限工作区键，请勿在 `Predictor.__init__` 中硬依赖它们）。",
        "- `profile.md`：预计算的列分布、自相关与起始模板完整逐格基准画像（可直接参考，免去重复写基础 EDA）。",
        "- `start_eval.json`（若有起始模板）：宿主预计算的起始模板 `evaluate_local` 完整 JSON（含总分、"
        "逐格技能与 RMSE），切勿在未改代码前空跑 `evaluate_local`。",
        "- `background.md`：任务提供的背景资料。",
        *(["- `expert.md`：领域专家的提示，以及对以往回合中问题的回答。"] if expert else []),
        "",
        f"本地检验（`evaluate_local`）：拟合用 {bounds['local_fit_end']} 之前的行，检验期为 "
        f"{bounds['local_check'][0]} 至 {bounds['local_check'][1]}。",
        f"隐藏的评分时期从 {bounds['scored'][0]} 开始，约 {bounds['scored_days']} 天，这里没有它的数据。",
        "",
        "日表和周表的数值已按可得时间对齐：一行里出现的值，在这一时刻确实已经可知。",
        "",
        "| 列 | 含义 | 角色 | 单位 | 覆盖率 |",
        "|---|---|---|---|---|",
    ]
    for name, share in coverage.items():
        spec = frame.specs[name]
        mark = "（目标）" if name in bench.task.target_names else ""
        unit = UNIT_LABELS.get(spec.unit, spec.unit)
        lines.append(f"| `{name}` | {spec.label}{mark} | {spec.role} | {unit} | {share:.0%} |")
    return "\n".join(lines) + "\n"


def _acquired_resources_summary() -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Read host ``AcquiredResourceRegistry`` for TASK.md visibility (safe empty fallback)."""

    try:
        from .models import acquire as acquire_mod

        root_path = acquire_mod.acquired_models_root()
        reg = acquire_mod.AcquiredResourceRegistry(root_path)
        models = [dict(m) for m in reg.list_models() if isinstance(m, Mapping)]
        packages = [dict(p) for p in reg.list_packages() if isinstance(p, Mapping)]
        return str(root_path), models, packages
    except Exception:
        return "", [], []


def _model_tools_section(model_context: Any) -> str:
    """Concise Mode B appendix describing enabled model tools and ``ecogym_models`` usage."""

    cfg = getattr(model_context, "config", None)
    acquire_on = bool(getattr(cfg, "model_acquire_enabled", True))
    pretrained_on = bool(getattr(cfg, "model_pretrained_enabled", False))
    training_on = bool(getattr(cfg, "model_training_enabled", True))
    device = str(getattr(cfg, "model_device", "auto") or "auto")
    allowed = tuple(getattr(model_context, "allowed_models", ()) or ())
    acq_dir, acq_models, acq_packages = _acquired_resources_summary()
    show_acquired_docs = bool(acquire_on or acq_models or acq_packages)

    hw_label = f"目标设备 `{device}`"
    caps_models: dict[str, dict[str, Any]] = {}
    runtime_ready = False
    try:
        from .models.catalog import probe_capabilities

        caps = probe_capabilities(device)
        hw = caps.get("hardware") or {}
        label = str(hw.get("label") or "").strip()
        eff_dev = str(hw.get("effective_device") or device).strip()
        if label:
            cuda_tag = "，CUDA 可用" if hw.get("cuda_available") and eff_dev == "cuda" else ""
            hw_label = f"实际硬件 `{label}`（运行设备 `{eff_dev}`{cuda_tag}）"
        caps_models = dict(caps.get("models") or {})
        runtime_ready = bool(caps.get("model_runtime_ready", False))
    except Exception:
        pass

    grouped_lines: list[str] = []
    unavailable_notes: list[str] = []
    buckets: dict[str, list[str]] = {}
    try:
        from .models.catalog import ALL_MODEL_TOOLS, GROUP_META, MODEL_CATALOG

        unknown: list[str] = []
        for mid in allowed:
            if not pretrained_on and mid in MODEL_CATALOG:
                continue
            spec = ALL_MODEL_TOOLS.get(mid)
            if spec is None:
                unknown.append(mid)
                continue
            st = str((caps_models.get(mid) or {}).get("status") or "")
            if not spec.supported or st == "unsupported":
                unavailable_notes.append(f"`{mid}`（未支持）")
                continue
            if st == "gated":
                unavailable_notes.append(f"`{mid}`（需 HF 权限）")
                continue
            if st == "cuda_only":
                unavailable_notes.append(f"`{mid}`（仅 CUDA）")
                continue
            if runtime_ready and st == "missing_dep":
                unavailable_notes.append(f"`{mid}`（缺依赖）")
                continue
            buckets.setdefault(spec.group, []).append(mid)
        for gid, label, _category in GROUP_META:
            items = buckets.get(gid)
            if items:
                grouped_lines.append(f"  - **{label}**：" + "、".join(f"`{item}`" for item in items))
        if unknown:
            grouped_lines.append("  - **其他启用项**：" + "、".join(f"`{item}`" for item in unknown))
    except ImportError:
        if allowed:
            grouped_lines.append("  - **已启用标识**：" + "、".join(f"`{item}`" for item in allowed))
    if not grouped_lines:
        if not pretrained_on and training_on:
            grouped_lines.append(
                "  - （零预下载外部基座；支持单任务自定义因果现训 `fit_custom_model`、"
                "自训制品推理 `predict_artifact` 与内置训练器，调用 `ecogym_models.list_available()` 实时查看）"
            )
        else:
            grouped_lines.append("  - （当前配置下无可用模型标识，请调用 `ecogym_models.list_available()` 实时查看）")

    submodes = []
    if pretrained_on:
        submodes.append("开源预训练基座调用")
    if training_on:
        submodes.append("自主架构因果现训与制品推理" if not pretrained_on else "因果现训与制品推理")
    if acquire_on and not pretrained_on:
        submodes.append("按需动态获取资源的离线加载")
    submode_text = " + ".join(submodes) if submodes else "未启用子能力"

    unavail_line = (
        [f"- **当前不可用（请跳过，切勿调用）**：{'、'.join(unavailable_notes)}。"]
        if unavailable_notes else []
    )
    acquired_lines: list[str] = []
    if show_acquired_docs:
        if acq_models or acq_packages:
            acquired_lines.append("- **外循环智能体已动态获取的本地只读资源（无网 GPU 沙箱内可直接离线复用）**：")
            if acq_dir:
                acquired_lines.append(f"  - **只读权重根目录（`ECOGYM_ACQUIRED_MODELS_DIR`）**：`{acq_dir}`")
            if acq_packages:
                pkg_items = []
                for p in acq_packages[:12]:
                    pname = str(p.get("name") or p.get("spec") or "").strip()
                    pver = str(p.get("version") or "").strip()
                    if pname:
                        pkg_items.append(f"`{pname}`（`{pver}`）" if pver else f"`{pname}`")
                if pkg_items:
                    acquired_lines.append("  - **已安装的 `model-python` PyPI 包**：" + "、".join(pkg_items))
            if acq_models:
                mod_items = []
                for m in acq_models[:12]:
                    rid = str(m.get("repo_id") or "").strip()
                    rev = str(m.get("resolved_revision") or m.get("revision") or "").strip()
                    smb = m.get("size_mb")
                    if smb is None and isinstance(m.get("size_bytes"), (int, float)):
                        smb = round(float(m["size_bytes"]) / (1024.0 * 1024.0), 2)
                    meta_parts = [
                        p
                        for p in (
                            rev[:12] if rev else "",
                            f"{float(smb):.1f} MB" if isinstance(smb, (int, float)) else "",
                        )
                        if p
                    ]
                    meta_suffix = f"（{'，'.join(meta_parts)}）" if meta_parts else ""
                    if rid:
                        mod_items.append(f"`{rid}`{meta_suffix}")
                if mod_items:
                    acquired_lines.append(
                        "  - **已下载的本地只读权重仓库**："
                        + "、".join(mod_items)
                        + "（在 `fit_custom_model` / Track-2 `model_def.py` / "
                        "`train_standalone_model(trainer_or_script=...)` "
                        "的隔离 `model-python` 沙箱内用 `ecogym_models.acquired_model_path(repo_id)` "
                        "获取本地路径并配合 `local_files_only=True` 离线加载；切勿直接在 `predictor.py` 主进程加载）"
                    )
        elif not pretrained_on:
            acquired_lines.append(
                "- **外循环动态获取的本地资源**：当前尚未下载外部模型权重或安装额外 PyPI 包"
                "（环境零预下载；可用 `ecogym_models.list_acquired_models()` 实时确认）。"
            )

    tsfm_avail = list(buckets.get("tsfm") or ())
    tabfm_avail = list(buckets.get("tabfm") or ())
    tabular_avail = list(buckets.get("tabular_trainer") or ())
    seq_avail = list(buckets.get("sequence_trainer") or ())

    if pretrained_on:
        pretrained_avail = [*tsfm_avail, *tabfm_avail]
        cached_pretrained = [
            m for m in pretrained_avail if (caps_models.get(m) or {}).get("weights_cached") is True
        ]
        uncached_pretrained = [
            m for m in pretrained_avail if (caps_models.get(m) or {}).get("weights_cached") is False
        ]
        if pretrained_avail and len(cached_pretrained) == len(pretrained_avail):
            cache_clause = "宿主常驻 ML/GPU Worker 已本地缓存以下可用基座模型权重与附加训练器"
        elif cached_pretrained and uncached_pretrained:
            cached_list = "、".join(f"`{m}`" for m in cached_pretrained[:6])
            cache_clause = (
                f"宿主常驻 ML/GPU Worker 已就绪（本地已缓存权重：{cached_list}；"
                "其余可用预训练基座首次调用时由宿主按需拉取并缓存）"
            )
        elif uncached_pretrained:
            cache_clause = (
                "宿主常驻 ML/GPU Worker 已就绪（可用预训练基座权重首次调用时由宿主按需下载并缓存，"
                "而非全部预先本地缓存）"
            )
        else:
            cache_clause = (
                "宿主常驻 ML/GPU Worker 已就绪（可用预训练基座按本地缓存或首次调用时由宿主按需下载加载）"
            )

        rec_parts: list[str] = []
        if tsfm_avail:
            tsfm_str = "、".join(f"`{m}`" for m in tsfm_avail[:4])
            has_cov_tsfm = any(m.endswith("_cov") or "timesfm" in m for m in tsfm_avail)
            cov_hint = "（协变量基座在已知未来任务务必开 `use_known_future=True`）" if has_cov_tsfm else ""
            rec_parts.append(f"连续物理序列优先试 {tsfm_str}{cov_hint} + 因果残差校准")
        non_sandbox_tabular = [m for m in tabular_avail if m not in ("lightgbm", "xgboost", "sklearn")]
        if tabfm_avail and non_sandbox_tabular:
            tabfm_str = "、".join(f"`{m}`" for m in tabfm_avail[:3])
            tab_tr_str = "、".join(f"`{m}`" for m in non_sandbox_tabular[:3])
            rec_parts.append(
                f"表格/批次周期及多协变量控制任务优先试 {tabfm_str}"
                f"（批量推理，保留原生 `NaN` 并注入已知未来特征）及 {tab_tr_str}"
            )
        elif tabfm_avail:
            tabfm_str = "、".join(f"`{m}`" for m in tabfm_avail[:3])
            rec_parts.append(
                f"表格/批次周期及多协变量控制任务优先试 {tabfm_str}"
                "（批量推理，保留原生 `NaN` 并注入已知未来特征）"
            )
        elif non_sandbox_tabular or seq_avail:
            alt_items = [*non_sandbox_tabular[:3], *seq_avail[:2]]
            alt_str = "、".join(f"`{m}`" for m in alt_items)
            rec_parts.append(f"表格/多协变量与深度时序任务优先试 {alt_str}")

        rec_body = (
            "；".join(rec_parts) + "，"
            if rec_parts
            else "先调用 `ecogym_models.list_available()` 确认当前可用模型与训练器，"
        )
        intro_lines = [
            (
                f"- **重要**：当前回合已启用预测模型工具（{submode_text}；{hw_label}）。"
                "沙箱 Python 已预装 `numpy`/`pandas`/`scipy`/`scikit-learn`/`statsmodels`/`lightgbm`/`xgboost`，"
                f"同时**{cache_clause}**，"
                "在工作区脚本与 `submission/predictor.py` 中直接 `import ecogym_models`"
                " 即可跨进程调用，**无需在沙箱内安装任何包**。"
            ),
            (
                "- **强烈建议尽早基准评测可用 GPU 基座/深度模型（切勿仅停留在纯 CPU 树模型）**："
                "在早期实验中应尽快实测并对比当前可用模型与本地特征工程/残差校准/融合效果——"
                f"{rec_body}"
                "并在 `Predictor.fit()` 中用全部可见历史重训；"
                "若某模型在本地双折校验上无正增益，请果断舍弃或改为与轻量模型加权集成。"
            ),
        ]
    else:
        acquired_intro_clause = (
            "；若外循环智能体已基于调研按需安装了开源框架或下载了本地权重，亦可在无网 GPU 沙箱内通过 "
            "`ecogym_models.list_acquired_models()` / `ecogym_models.acquired_model_path(repo_id)` 与 "
            "`ECOGYM_ACQUIRED_MODELS_DIR`（`local_files_only=True`）只读离线加载并封装、微调、校准或集成"
            if show_acquired_docs
            else ""
        )
        intro_lines = [
            (
                f"- **重要（自主建模与自训模式 · 零预下载模型权重）**：当前回合已启用 Mode B 自主训练与推理底座"
                f"（{submode_text}；{hw_label}）。**本环境不预下载任何外部预训练基座模型**；"
                "沙箱 Python 预装 `numpy`/`pandas`/`scipy`/`scikit-learn`/`statsmodels`/`lightgbm`/`xgboost`，"
                "宿主无网降权 GPU/CPU `model-python` 底座额外提供 `torch`/`torchdiffeq`/`catboost`/`onnxruntime`/"
                "`safetensors` 通用建模算子"
                f"{acquired_intro_clause}。"
                "在工作区脚本与 `submission/predictor.py` 中直接 `import ecogym_models` "
                "即可调用，**无需在沙箱内安装任何包或联网**。"
            ),
            (
                "- **推荐自主建模闭环（自研架构现训 + 已获取资源离线复用 + 轻量模型融合）**："
                "1) 若外循环已训练并归档跨任务模型制品"
                "（见 `ecogym_models.list_available()` 或 `submission/model_tools.json`），"
                "优先通过 `predict_artifact` / `load_artifact_tensors` 调用并叠加本地因果残差校准；"
                "2) 针对当前任务的特定目标/控制/已知未来协变量结构，在 `Predictor.fit(history, future=...)` 中通过 "
                "`ecogym_models.fit_custom_model` / `predict_custom_model`（无网隔离 GPU `model-python` 沙箱，支持 "
                "PyTorch / `torchdiffeq` Neural ODE / 单调约束网络 / 状态空间模型"
                + (
                    "，且可读取 `ECOGYM_ACQUIRED_MODELS_DIR` 中的外循环已下载权重离线微调/封装"
                    if show_acquired_docs
                    else ""
                )
                + "）或带 `future` 的 `fit_sequence` / `fit_tabular` 严格因果现训；"
                "3) 轻量 CPU GBDT（`lightgbm`/`xgboost`/`sklearn`）直接在沙箱进程内运行零 IPC 开销，"
                "并与自训或离线加载模型在本地检验期上严格对比消融，只保留带来稳定净增益与高探针合规的组合。"
            ),
        ]

    api_lines = [
        "  - `ecogym_models.list_available()`：查询当前可用的训练器、能力与已有自训制品列表。"
        if not pretrained_on
        else "  - `ecogym_models.list_available()`：查询当前可用的模型、训练器与已有制品列表。",
    ]
    if pretrained_on:
        api_lines.append(
            "  - `ecogym_models.forecast_tsfm(model_id, history, spec, use_raw_history=True, "
            "use_known_future=None, mask_future_columns=None, mask_future_roles=None, "
            "covariates=None, future_covariates=None, "
            "future_to_past_col_map=None, context_length=512, max_covariates=32, **params)`：调用时序预训练基座；"
            "`use_raw_history=True` 触发全阶段因果预热缓存（第 1 步在 GPU 批量预热，第 2..N 步命中内存缓存；"
            "回退仅使用 `try/except Exception`，勿按第 1 步延迟熔断）；"
            "`mask_future_columns` 支持全局列名列表或按目标字典 `{target_col: [col, ...], '*': [...]}`"
            "（保持 `raw_history` 密集预热缓存、零 batch-1 退化）；"
            "含 `known_future_columns` 的任务在裁判期默认或设 `use_known_future=True` 自动注入未来协变量，"
            "自定义输入（`use_raw_history=False`）时传 `future_covariates=future`。"
        )
        api_lines.append(
            "  - `ecogym_models.forecast_tsfm_batch(model_id, history, spec, origins, *, future=None, "
            "use_known_future=None, mask_future_columns=None, mask_future_roles=None, "
            "context_length=512, max_covariates=None, return_dict=False, **params)`："
            "**`fit()` 折外（OOF）因果批量推理**。将多个 0-based `origins` 合并为单次 GPU 批处理"
            "（每起点严格仅见 `history[:o+1]`，复用 `forecast_tsfm` 逐起点缓存；`future` 可直传 `fit()` 收到的 "
            "dict/3D/列表，`mask_future_columns` 支持全局列表或按目标映射 `{target_col: [col, ...]}`，"
            "配合 `mask_future_roles=['action']` 可做精确反事实/控制盲 OOF 校准），"
            "切勿在 `fit()` 中循环串行调用 `forecast_tsfm`。"
        )
    if training_on:
        api_lines.append(
            "  - `handle = ecogym_models.fit_custom_model(script_source, history, spec, *, future=None, "
            "config=None, timeout=180.0)` + "
            "`ecogym_models.predict_custom_model(handle, history, spec, *, future=None)`："
            "**单任务因果自研架构现训与推理**。在无网降权 `model-python` GPU 沙箱中执行你编写的自研模型脚本"
            "（脚本定义 `fit(history, spec, future=None, config=None) -> dict[str, np.ndarray] | "
            "tuple[weights, meta]` 与 "
            "`predict(weights, history, spec, future=None, meta=None) -> dict[str, list[float]] | np.ndarray`；"
            "可使用 `torch`/`torchdiffeq`/`numpy`/`scipy`/`catboost` 等通用算子），严格仅接收 `Predictor.fit()` / "
            "`forecast()` 传入的因果 `history` 与 `future`，零未来泄漏，适合针对跨领域异构 Schema 从零训练"
            "含未来协变量与物理/单调约束的神经网络或状态空间世界模型。"
        )
    if pretrained_on:
        tab_remote_examples = [
            *tabfm_avail[:2],
            *[m for m in tabular_avail if m not in ("lightgbm", "xgboost", "sklearn")][:3],
        ]
        tab_remote_str = (
            "/".join(f"`{m}`" for m in tab_remote_examples)
            if tab_remote_examples
            else "宿主提供的深度/GPU 表格训练器（见 `list_available()`）"
        )
        api_lines.append(
            "  - `handle = ecogym_models.fit_tabular(model_id, X_train, y_train, *, action_monotonicity=None, "
            "config=None, seed=0)` + "
            "`ecogym_models.predict_tabular(handle, X_test)` / `ecogym_models.predict_tabular_batch(requests)`："
            "轻量 CPU GBDT（`lightgbm`/`xgboost`/`sklearn`）优先沙箱进程内直调；"
            f"`fit_tabular`/`predict_tabular` 保留给 {tab_remote_str}"
            "（支持原生 `NaN`；可选传 `action_monotonicity` 透传 GBDT 单调约束并屏蔽中性列），"
            "推理时按句柄批量拼接 `(n_targets, F)` 并优先使用 `predict_tabular_batch`。"
        )
    elif training_on:
        api_lines.append(
            "  - `handle = ecogym_models.fit_tabular(model_id, X_train, y_train, *, action_monotonicity=None, "
            "config=None, seed=0)` + "
            "`ecogym_models.predict_tabular(handle, X_test)` / `ecogym_models.predict_tabular_batch(requests)`："
            "在拟合期构建特征（含已知未来控制/外生特征；可选传 `action_monotonicity` 透传 GBDT 单调约束并屏蔽中性列）"
            "并调用表格训练器。"
            "**【轻量 CPU GBDT 优先沙箱直调】** `lightgbm`、`xgboost`、`sklearn` 已预装在沙箱 Python 中，"
            "进程内直调零 IPC 开销最快；将 `fit_tabular` / `predict_tabular` 保留给 GPU/沙箱未装训练器"
            "（`catboost`、`tabm`、`realmlp`；均支持原生 `NaN`），"
            "并在 `forecast()` 内用 `(n_targets, F)` 批量矩阵 + `predict_tabular_batch([(h1, X1), ...])` 合并往返。"
        )
    if training_on:
        api_lines.extend([
            (
                "  - `handle = ecogym_models.fit_sequence(trainer_id, history, spec, *, future=None, "
                "future_columns=None, action_monotonicity=None, two_stage_orthogonal=False, "
                "control_blind=False, config=None, seed=0)` + "
                "`ecogym_models.predict_sequence(handle, history_tail, *, future=None, "
                "future_columns=None, spec=None)`："
                "在拟合期严格因果现训内置深度序列模型（支持传入已知未来协变量 `future` 与 `future_columns`，"
                "以及领域无关 `action_monotonicity` 符号/中性约束、"
                "`two_stage_orthogonal` 两阶段正交拟合与 `control_blind` 模式）。"
            ),
            (
                "  - `ecogym_models.predict_artifact(digest, payload, *, future=None, spec=None)` / "
                "`ecogym_models.load_artifact_tensors(digest)`：调用或加载已训练的不可变无 pickle 自研模型制品"
                "（支持 Track-1 `.onnx` 与 Track-2 无网降权沙箱 `model_def.py` + `.safetensors`/`.npz`；"
                "如使用制品，可在 `submission/model_tools.json` 声明领域无关别名）。"
            ),
        ])
    if show_acquired_docs:
        api_lines.append(
            "  - `ecogym_models.list_acquired_models()` / `ecogym_models.list_acquired_packages()` / "
            "`ecogym_models.acquired_model_path(repo_id, *, revision=None)`："
            "**离线只读查询外循环智能体已动态获取的本地权重与 PyPI 包**。"
            "注意：`predictor.py` 主进程运行在轻量 `runtime.python` 中，"
            "**不要在 `predictor.py` 顶层直接导入动态安装包或加载权重文件**；"
            "实际加载动态安装包与只读权重（`acquired_model_path(repo_id)` / "
            "`os.environ['ECOGYM_ACQUIRED_MODELS_DIR']`，"
            "务必传 `local_files_only=True`）必须在隔离 `model-python` 沙箱内进行——"
            "即 `fit_custom_model` / `predict_custom_model` 脚本、"
            "Track-2 `model_def.py` 或 `train_standalone_model(trainer_or_script=...)`。"
        )

    section_title = (
        "## 预测模型工具（Mode B · `ecogym_models`）"
        if pretrained_on
        else "## 自主建模与自训工具（Mode B · `ecogym_models`，零预下载权重）"
    )
    ready_heading = (
        "- **当前就绪模型与训练器**："
        if pretrained_on
        else "- **当前就绪自主训练器与算子能力**："
    )
    lines = [
        section_title,
        "",
        *intro_lines,
        ready_heading,
        *grouped_lines,
        *acquired_lines,
        *unavail_line,
        "- **统一接口（在工作区经本机受控代理、在裁判期经无网络 `causal_stream/3` 协议自动路由）**：",
        *api_lines,
        (
            "- 严禁在 `submission/` 中保存大权重或 `.pkl`/`.pt` 文件；"
            "大张量交换由 `ecogym_models` 自动走沙箱内 `_ecogym_ipc/` 完成。"
        ),
    ]
    return "\n".join(lines) + "\n"


def task_brief(bench: Bench, bounds: dict[str, Any], *, minutes: float, tokens: int, deadline: float,
               limits: Limits, start_local: float | None = None, selection_policy: str | None = None,
               model_context: Any | None = None, modules: Sequence[Any] | None = None) -> str:
    """Describe the task, including the active submission policy and any starting score."""

    from .tools import (  # tools imports this module
        DEFAULT_LOCAL_SELECTION,
        SINGLE_WINDOW_SELECTION,
        selection_rule_text,
    )

    task = bench.task
    if task.known_future_roles:
        kf_roles = "、".join(f"`{role}`" for role in task.known_future_roles)
        known_now = (
            f"已知未来协变量（角色 {kf_roles}）在 `fit(history, future=None)`、"
            "`forecast(history, future=None)` / `forecast_step(ts, row, future=None)` 中按时距提供"
            "（可见期文件 `data/future_known.npz`，超出阶段边界的条目严格掩蔽为 NaN；"
            "**注意 `fit` 与 `forecast` 的 `future` 形状不同**：`fit(history, future)` 传入 "
            "`dict[str, np.ndarray]`，每列为 `(len(history), max_h)` 二维数组，列索引 `h-1` 对应 `t+h`；"
            "`forecast(history, future)` / `forecast_step(ts, row, future)` 传入当前起点的 "
            "`pandas.DataFrame`，形状为 `(max_h, C_fut)`，"
            "行 `iloc[h-1]` 对应 `t+h`，列为 `spec['known_future_columns']`）；"
            "对于单步脉冲/事件型未来控制（仅在某一步触发但影响延续至后续多步，对应 `step_1` 反事实探针），"
            "除读取 `iloc[h-1]` 终点值外，请务必构造跨区间 `1..h` 的累计和/均值/近度路径特征"
            "（如 `future[col].iloc[:h].sum()` 或 `mean()`），"
            "确保单步干预在全部 `h >= 1` 时距上均具一致的物理方向响应；"
            "其余输入列只用到起点为止。"
        )
    elif "action" in task.exogenous_roles:
        known_now = "`action` 角色的列（控制设定值等）在起点已知；其余输入列也只用到起点为止。"
    else:
        known_now = "输入列只用到起点为止。"
    targets = "、".join(f"`{target}`（{bench.frame.specs[target].label}，"
                        f"{UNIT_LABELS.get(bench.frame.specs[target].unit, bench.frame.specs[target].unit)}）"
                        for target in task.target_names)
    step = bench.frame.step
    horizons = "、".join(f"{h} 步" for h in task.horizons)
    references = reference_scores(bench, LOCAL_STAGE)
    reference_text = "；".join(f"{name} {value:+.3f}" for name, value in references.items())
    finite_refs = [
        float(val)
        for val in references.values()
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    ]
    max_ref_local = max(finite_refs) if finite_refs else None
    ref_weak_floor = max(_WEAK_START_FLOOR, max_ref_local) if max_ref_local is not None else _WEAK_START_FLOOR
    relative_weak_note = (
        f"（当前起始模板本地分 {start_local:+.4f} 低于本任务本地参考门槛 {ref_weak_floor:+.4f}，"
        "建议尽早洁净重写专用建模脚本而非在旧模板上小修小补）"
        if (start_local is not None and math.isfinite(start_local) and start_local < ref_weak_floor)
        else ""
    )
    kinds = "，".join(f"{cell} 用{'季节值' if kind == 'seasonal' else '持续性'}"
                     for cell, kind in bench.baselines.kinds.items())
    ends = time.strftime("%Y-%m-%d %H:%M", time.localtime(clock.wall(deadline)))
    skill_line = (f"- 每个目标与时距组成一个格，格内技能 = (RMSE基线 − RMSE) / max(RMSE, RMSE基线)，"
                  f"大于 0 表示优于基线。基线是在拟合期上逐格选定的朴素预报：{kinds}。")
    scored_line = (f"- **正式成绩**来自可见数据之后的隐藏时期，约 {bounds['scored_days']} 天，你看不到这段数据。"
                   f"裁判先用隐藏时期之前的全部数据调用 `fit`，然后逐个时间步送入新观测，"
                   f"每收到一个时间步就调用 `forecast`，宿主按规定的起点计分。")
    submit_line = ("- 提交内容是 `submission/` 目录：`predictor.py` 中的 `Predictor` 类，接口见文件头；"
                   "同目录下的其他 Python 模块可以导入（如 `ecotk/`）。")
    limit_line = (f"- 时限：`fit` ≤ {limits.fit_seconds:.0f} 秒；"
                  f"单次 `forecast` ≤ {limits.forecast_seconds:.0f} 秒；"
                  f"拟合加全部预报 ≤ {limits.total_seconds:.0f} 秒。结果要确定（固定随机种子）。")
    policy = selection_policy or DEFAULT_LOCAL_SELECTION
    rule = "按上面的规则评分"
    if start_local is None:
        rule_line = ("- **评分用哪个程序**：没有起始程序。"
                     + ("以最后一次成功的提交为准。\n" if policy == SINGLE_WINDOW_SELECTION
                        else "在完成本地检验且覆盖完整的提交中，使用本地总分最高者。\n"))
    else:
        rule_line = (f"- **评分用哪个程序**：`submission/` 里原有的程序是起始程序，"
                     f"其本地总分为 {start_local:+.4f}。{selection_rule_text(policy)}"
                     "本地检验期比隐藏期短得多，本地只高一点的改动常常不能在隐藏期上成立。\n")
    base = f"""# 任务：{task.title}

## 目标

在每个预报起点 t，预测 {targets} 在 t+h 的值，h = {horizons}（时间步长 {step}）。

## 评分

{skill_line}
- 总分是各格技能的加权平均（各目标等权，每个目标的时距等权）。缺失的预报按 −1 计入；预报会被裁剪到目标的物理范围。
{scored_line}
- 本地检验期上的参考成绩（宿主内置方法，只用拟合期拟合）：{reference_text}。

## 数据与信息集

- 数据都在 `data/` 下，先读 `data/README.md`、`data/profile.md` 与 `data/start_eval.json`（已预计算各列分布与起始模板全部逐格本地基准，**切勿在未改代码前空跑 `evaluate_local`**）。
- 预报只能使用起点及以前的观测。{known_now}
- 沙箱只允许写入当前工作区目录：临时探针脚本、内部交叉验证与代码备份请放在 `./notes/` 或 `$TMPDIR` 下，**严禁读写 `/tmp/`**（`cp … /tmp && 补丁` 会因失败导致补丁静默未执行）；起始模板的只读备份已预置在 `notes/start_backup/`（不包含在 `submission/` 中），供对比或恢复参考；修改代码优先用 `edit` 工具或 Python（macOS 的 BSD `sed -i` 需写 `sed -i ''`）；`PYTHONPATH` 已包含 `submission/`，`from predictor import Predictor` 与 `from ecotk import backtest` 可在工作区任意子目录直接导入；工作区以外的文件和网络均不可访问，`web_search` 可以用来查资料。
- **严禁 `sleep` 轮询后台进程**：不要把脚本丢到后台再用 `sleep N && ps/tail/ls/cat` 循环空等（连续 `sleep` 轮询会触发网关熔断提前中止回合）；请在前台同步运行有界时长的实验脚本（或使用明确 `timeout`）。

## 提交

{submit_line}
{rule_line}- **增量修补与洁净重写逃生通道**：若在起始模板上做过 **2 次**局部增量修改经 `evaluate_local` 检验仍未通过替换门槛{relative_weak_note}，请勿继续在冗长模板上盲目微调——直接对照 `notes/start_backup/` 另起一份 150–250 行干净专用 `predictor.py` 做验证对比（裁判在无通过提交时会自动回退使用原起始模板保底，洁净重写零回退风险）；若充分验证后候选仍无法超越健康起始模板，调用 `keep_start(reason)` 干净收尾。
- **规则优先级**：若 `AGENTS.md`（可能继承自早期 Harness 版本）中关于评分选择规则、门槛、是否先空跑 `evaluate_local` 或未提交保底的说明与本文件（`TASK.md`）或工具返回不一致，**一律以 `TASK.md` 和工具返回为准**。
- 运行环境：Python 3.12，已装 numpy、pandas、scipy、scikit-learn、statsmodels、lightgbm、xgboost；不能安装其他包，不能联网。
{limit_line}
- `submission/` 最多 20 MB、300 个文件，不能有符号链接。

## ecogym 工具（MCP）

- 每个 ecogym 工具返回均含真实剩余清醒分钟数 `minutes_left`。
- `task_info`：剩余时间与 token、已提交版本、本地成绩与当前评分对象。
- `classical_reference`：试算内置经典方法在本地检验期上的汇总成绩。
- `evaluate_local`：按裁判协议在本地检验期上运行 `submission/`，返回总分、逐格技能、反事实探针摘要（若任务声明）、耗时 `seconds` 与运行期诊断告警。
- `submit`：保存当前 `submission/` 快照并在本地检验期上运行；{rule}。
- `keep_start`：在充分验证候选方案均不如当前有效起始模板后，结构化声明保留起始模板（传入 `reason`）并结束本轮调优。
- `note`：记录发现、经验或无效方向（`finding` / `lesson` / `dead_end`）。
- `ask_expert`：给领域专家留言（异步，不阻塞当前回合）。

## 预算

{minutes:.0f} 分钟，截止约 {ends}（休眠与上游卡顿自动顺延，**以工具返回 `minutes_left` 为准**）；最多 {tokens:,} 个计费 token（缓存输入按 1/10 计）。
- 弱基线起步时，尽早完成第一版可运行模型并调用 `evaluate_local` + `submit` 锁定保底里程碑。
- 剩 ≥4 分钟且仍有结构性思路可继续迭代；慢模型在剩 ≤25% 时间时停止大网格并完成提交、记 `note` 与最终回复。
到截止时间时，进程会被终止，{rule}。

## 最终回复

用中文写：最终方法、本地成绩（总分与逐格）、有效与无效的尝试、给后续回合的经验。
"""  # noqa: E501 (the agents read this text as it is: its lines are not wrapped)
    out = base
    if modules:
        mod_section = module_summary_markdown(modules)
        if mod_section:
            out = out + "\n" + mod_section
    if model_context is not None and getattr(model_context, "enabled", False):
        out = out + "\n" + _model_tools_section(model_context)
    return out


__all__ = [
    "LOCAL_STAGE",
    "SCORED_STAGE",
    "boundaries",
    "data_profile",
    "export_visible",
    "provision_start_backup",
    "task_brief",
]
