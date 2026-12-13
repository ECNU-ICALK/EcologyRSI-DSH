#!/usr/bin/env python3
"""Generate publication-grade, strictly same-split fair comparison charts (Colab & local safe).

Reads EVERY external baseline score and evolution milestone dynamically from
``benchmark_summary.json`` (never crashes with ``KeyError`` on renamed, added,
or smoke/subset runs) and renders up to three high-DPI PNG figures:

1. ``benchmark-dual-domain-overview.png`` — Side-by-side Greenhouse + Microcosm overview
   (falls back cleanly to single-domain or smoke/partial results when only a subset ran).
2. ``benchmark-greenhouse-fair.png`` — Left: Train split (8 compartments); Right: Holdout
   split (Sonoma + IUACAAS, strictly excluding train-only milestones).
3. ``benchmark-microcosm-fair.png`` — Left: Train split (8 conditions, B1/B2 markers);
   Right: Holdout split (4 unseen conditions, strictly excluding train-only milestones).

Colab safety guarantees:
- Forces ``MPLBACKEND=Agg`` before importing ``pyplot``.
- Detects installed CJK fonts cleanly; defaults to clean publication English on Linux/Colab
  when CJK fonts are absent so rendered PNGs NEVER contain missing-glyph boxes (``□□□``).
- Supports multi-seed ``± std`` horizontal error bars automatically when present.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_JSON = REPO_ROOT / "benchmarks" / "external_baselines" / "results" / "benchmark_summary.json"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "images"

# Colorblind-friendly, high-contrast publication palette aligned with the Four-Track taxonomy
PALETTE: dict[str, str] = {
    "evo_best": "#D62839",      # Track IV: EcoGym best / adopted self-evolution
    "evo_prev": "#F08080",      # Track IV: earlier evolution milestone
    "tsfm_tabfm": "#2563EB",    # Track I: Pretrained GPU foundation models (TSFM / TabFM)
    "tree_online": "#0D9488",   # Track III: Online causal streaming / adaptive competitors
    "gbdt_ml": "#D97706",       # Track II (CPU): GBDTs, trees, statistical, ecology & SciML
    "dl_scratch": "#7C3AED",    # Track II (GPU/DL): From-scratch deep TS / tabular DL / ODE / RNN
    "builtin": "#64748B",       # Built-in reference baselines
}

LEGEND_ITEMS_EN: list[tuple[str, str]] = [
    ("evo_best", "Track IV: EcoGym Evolved Harness (Best)"),
    ("tsfm_tabfm", "Track I: Pretrained Foundation (TSFM / TabFM)"),
    ("tree_online", "Track III: R3 Online Causal Streaming"),
    ("gbdt_ml", "Track II: R2 Classical / GBDT / Ecology (CPU)"),
    ("dl_scratch", "Track II: R2 Deep TS / Tabular DL / SciML"),
    ("builtin", "Built-in Reference (expert_eq / recipe / naive)"),
]

LEGEND_ITEMS_ZH: list[tuple[str, str]] = [
    ("evo_best", "Track IV: EcoGym 自进化（最优/采纳）"),
    ("tsfm_tabfm", "Track I: 预训练基础模型 (TSFM / TabFM)"),
    ("tree_online", "Track III: R3 在线因果流式基线"),
    ("gbdt_ml", "Track II: R2 GBDT / 树 / 统计 / 生态动力学"),
    ("dl_scratch", "Track II: R2 从零深度时序 / 表格 DL / SciML"),
    ("builtin", "内置基准 (expert_eq / recipe_seed / naive)"),
]

_DL_SCRATCH_TOKENS = ("revin", "gru", "tabm", "realmlp", "mirnn", "nsm_ude", "patchtst", "itransformer", "timexer", "neuralode")
_CJK_FONT_CANDIDATES = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "WenQuanYi Micro Hei",
    "STHeiti",
    "Heiti TC",
    "Arial Unicode MS",
)


def classify_paradigm(method: str, row: Mapping[str, Any] | None = None) -> str:
    """Dynamically classify ANY method into a palette category without brittle hardcoded lookups."""
    track = str((row or {}).get("track") or "")
    regime = str((row or {}).get("regime") or "")
    low = method.lower()

    if track == "builtin" or low in ("naive", "recipe_seed", "recipe_seed_eq", "expert", "expert_equal_history"):
        return "builtin"
    if track == "track4_evo":
        return "evo_best"
    if track == "track3_r3_online" or regime == "R3_online" or low.startswith("online_") or low.endswith("_online"):
        return "tree_online"
    if track == "track1_foundation" or low.startswith(("chronos", "timesfm", "tirex", "tabicl", "tabpfn", "moirai")):
        return "tsfm_tabfm"
    if any(tok in low for tok in _DL_SCRATCH_TOKENS):
        return "dl_scratch"
    return "gbdt_ml"


def _configure_matplotlib(lang: str = "auto") -> tuple[str, str]:
    """Configure clean matplotlib style and resolve ``(font_name, effective_lang)`` without glyph boxes."""
    available = {f.name for f in fm.fontManager.ttflist}
    cjk_found = [name for name in _CJK_FONT_CANDIDATES if name in available]

    if lang == "zh" and cjk_found:
        eff_lang = "zh"
        chosen = cjk_found + ["DejaVu Sans"]
    elif lang == "auto" and cjk_found:
        # Prefer English on headless Linux/Colab unless CJK fonts are explicitly installed.
        eff_lang = "en" if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir() else "zh"
        chosen = (cjk_found + ["DejaVu Sans"]) if eff_lang == "zh" else ["DejaVu Sans"]
    else:
        eff_lang = "en"
        chosen = ["DejaVu Sans"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": chosen,
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#1E293B",
            "text.color": "#0F172A",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
        }
    )
    return chosen[0], eff_lang


def _load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_milestone(suite_data: Mapping[str, Any], prefix: str) -> dict[str, Any] | None:
    for m in suite_data.get("milestones", []):
        if str(m.get("name", "")).startswith(prefix):
            return dict(m)
    return None


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.xaxis.grid(True, linestyle="-", alpha=0.8, zorder=0)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)


def _auto_xlim(rows: Sequence[Mapping[str, Any]], extra_vals: Sequence[float] = ()) -> tuple[float, float]:
    vals: list[float] = [0.0]
    for r in rows:
        v = r.get("value")
        if isinstance(v, (int, float)) and math.isfinite(v):
            err = float(r.get("err") or 0.0)
            vals.extend([float(v) - err, float(v) + err])
        for k in ("ds18", "ds19", "b1", "b2"):
            dv = r.get(k)
            if isinstance(dv, (int, float)) and math.isfinite(dv):
                vals.append(float(dv))
    for ev in extra_vals:
        if math.isfinite(ev):
            vals.append(float(ev))
    lo = min(vals)
    hi = max(vals)
    span = max(hi - lo, 0.15)
    left = lo - 0.16 * span if lo < 0 else min(-0.02, lo - 0.05 * span)
    right = hi + 0.24 * span
    return (left, right)


def _draw_bars(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    *,
    expert_val: float | None,
    expert_label: str | None,
    xlim: tuple[float, float] | None = None,
    bar_height: float = 0.68,
    fontsize_tick: float = 8.8,
    fontsize_val: float = 8.2,
    show_dots: bool = False,
    dot_specs: tuple[tuple[str, str, str, str], ...] = (),
) -> None:
    """Draw horizontal ranked bars with optional error bars, dataset markers, and zero-collision labels."""
    n = len(rows)
    if n == 0:
        ax.text(0.5, 0.5, "No completed methods in this split", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    if xlim is None:
        xlim = _auto_xlim(rows, [expert_val] if expert_val is not None else ())
    y_pos = np.arange(n)

    ax.axvline(0.0, color="#64748B", linewidth=0.9, zorder=1)
    if expert_val is not None and math.isfinite(expert_val):
        ax.axvline(expert_val, color="#475569", linewidth=1.2, linestyle="--", zorder=2)

    for i, row in enumerate(rows):
        val = float(row["value"])
        err = row.get("err")
        cat = row["category"]
        color = PALETTE.get(cat, PALETTE["gbdt_ml"])
        is_evo_best = cat == "evo_best"
        is_evo_prev = cat == "evo_prev"
        edgecolor = "#7F1D1D" if is_evo_best else ("#B91C1C" if is_evo_prev else "none")
        lw = 1.4 if is_evo_best else (1.0 if is_evo_prev else 0.0)
        alpha = 0.96 if is_evo_best else (0.85 if is_evo_prev else 0.90)

        ax.barh(
            i,
            val,
            height=bar_height,
            color=color,
            edgecolor=edgecolor,
            linewidth=lw,
            alpha=alpha,
            zorder=3,
        )
        if isinstance(err, (int, float)) and math.isfinite(err) and err > 0:
            ax.errorbar(
                val,
                i,
                xerr=float(err),
                fmt="none",
                ecolor="#0F172A",
                elinewidth=1.0,
                capsize=2.5,
                zorder=4,
            )

        right_edge = val + (float(err) if isinstance(err, (int, float)) and math.isfinite(err) else 0.0)
        left_edge = val - (float(err) if isinstance(err, (int, float)) and math.isfinite(err) else 0.0)
        if show_dots and dot_specs:
            for key, marker, mcolor, _mlabel in dot_specs:
                dval = row.get(key)
                if isinstance(dval, (int, float)) and math.isfinite(dval):
                    ax.scatter(
                        [dval],
                        [i],
                        marker=marker,
                        s=32,
                        color=mcolor,
                        edgecolors="#FFFFFF",
                        linewidths=0.7,
                        zorder=5,
                    )
                    right_edge = max(right_edge, float(dval))
                    left_edge = min(left_edge, float(dval))

        span = xlim[1] - xlim[0]
        pad = 0.014 * span
        if row.get("val_text"):
            text = str(row["val_text"])
        elif isinstance(err, (int, float)) and math.isfinite(err) and err > 0:
            text = f"{val:+.4f}±{err:.3f}"
        else:
            text = f"{val:+.4f}"
        weight = "bold" if is_evo_best else "normal"
        tcolor = "#991B1B" if is_evo_best else ("#9F1239" if is_evo_prev else "#1E293B")

        if val >= 0:
            ax.text(
                right_edge + pad,
                i,
                text,
                va="center",
                ha="left",
                fontsize=fontsize_val,
                fontweight=weight,
                color=tcolor,
                bbox={"boxstyle": "square,pad=0.04", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78},
                zorder=6,
            )
        else:
            ax.text(
                left_edge - pad,
                i,
                text,
                va="center",
                ha="right",
                fontsize=fontsize_val,
                fontweight=weight,
                color=tcolor,
                bbox={"boxstyle": "square,pad=0.04", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78},
                zorder=6,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=fontsize_tick)
    for tick, row in zip(ax.get_yticklabels(), rows, strict=True):
        if row["category"] == "evo_best":
            tick.set_fontweight("bold")
            tick.set_color("#991B1B")
        elif row["category"] == "evo_prev":
            tick.set_color("#9F1239")

    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_ylim(n - 0.35, -0.85)
    _style_axis(ax)

    if expert_val is not None and expert_label and math.isfinite(expert_val):
        ax.text(
            expert_val + 0.008 * (xlim[1] - xlim[0]),
            -0.55,
            expert_label,
            va="center",
            ha="left",
            fontsize=8.0,
            color="#475569",
            style="italic",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.6},
            zorder=6,
        )


def _add_shared_legend(
    fig: plt.Figure,
    lang: str,
    extra_handles: list[Any] | None = None,
    *,
    y: float = 0.012,
) -> None:
    items = LEGEND_ITEMS_ZH if lang == "zh" else LEGEND_ITEMS_EN
    handles: list[Any] = [
        mpatches.Patch(
            facecolor=PALETTE[k],
            edgecolor="#7F1D1D" if k == "evo_best" else "none",
            linewidth=1.1 if k == "evo_best" else 0.0,
            label=lbl,
        )
        for k, lbl in items
    ]
    if extra_handles:
        handles.extend(extra_handles)
    ncol = 3 if len(handles) <= 6 else 4
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        handlelength=1.4,
        columnspacing=1.3,
    )


def _regime_tag(regime: str) -> str:
    if regime == "R3_online":
        return "R3"
    if regime == "R1_cal_fit":
        return "R1"
    return "R2"


def _collect_domain_rows(
    summary: Mapping[str, Any],
    suite_id: str,
    *,
    split: str = "train",
    include_milestones: bool = True,
    max_methods: int | None = None,
) -> tuple[list[dict[str, Any]], float | None, bool]:
    """Collect ranked rows dynamically from full suite results, or fall back to single-dataset/partial smoke rows."""
    suite = (summary.get("suites") or {}).get(suite_id) or {}
    methods = list(suite.get("methods") or [])
    ds_pair = tuple(suite.get("datasets") or ())
    is_partial = False

    rows: list[dict[str, Any]] = []
    expert_val: float | None = None

    if methods:
        val_key = "train_mean" if split == "train" else "holdout_mean"
        err_key = "train_std" if split == "train" else "holdout_std"
        ds_means_key = "dataset_train_means" if split == "train" else "dataset_holdout_means"
        for m_obj in methods:
            val = m_obj.get(val_key)
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                continue
            m = str(m_obj["method"])
            if m == "expert_equal_history":
                expert_val = float(val)
            d_means = m_obj.get(ds_means_key) or {}
            row: dict[str, Any] = {
                "method": m,
                "label": f"{m} ({_regime_tag(str(m_obj.get('regime', 'R2_static')))})",
                "value": float(val),
                "err": m_obj.get(err_key),
                "category": classify_paradigm(m, m_obj),
            }
            if len(ds_pair) == 2:
                k0 = "ds18" if ds_pair[0] == "agc_cucumber_2018" else "b1"
                k1 = "ds19" if ds_pair[1] == "agc_tomato_2019" else "b2"
                row[k0] = d_means.get(ds_pair[0])
                row[k1] = d_means.get(ds_pair[1])
            rows.append(row)

        if include_milestones:
            for ms in suite.get("milestones") or []:
                if "Gen 0" in str(ms.get("name", "")):
                    continue
                val = ms.get("train_mean") if split == "train" else ms.get("holdout_mean")
                if not isinstance(val, (int, float)) or not math.isfinite(val):
                    continue
                is_prev = "V8" in str(ms.get("name", ""))
                cat = "evo_prev" if is_prev else "evo_best"
                d_means = ms.get("dataset_train_means") or {}
                prefix = "* " if not is_prev else ""
                row = {
                    "method": str(ms["name"]),
                    "label": f"{prefix}{ms['name']} (R3)",
                    "value": float(val),
                    "category": cat,
                }
                if split == "train" and len(ds_pair) == 2:
                    k0 = "ds18" if ds_pair[0] == "agc_cucumber_2018" else "b1"
                    k1 = "ds19" if ds_pair[1] == "agc_tomato_2019" else "b2"
                    row[k0] = d_means.get(ds_pair[0])
                    row[k1] = d_means.get(ds_pair[1])
                rows.append(row)
    else:
        # Fallback for smoke / single-dataset / partial runs: aggregate any available dataset rows
        is_partial = True
        by_method: dict[str, list[tuple[float, dict[str, Any]]]] = {}
        for ds in ds_pair:
            ds_blk = (summary.get("datasets") or {}).get(ds) or {}
            pool = list(ds_blk.get("methods") or []) + list(ds_blk.get("partial_methods") or [])
            for m_obj in pool:
                val = m_obj.get("train_mean") if split == "train" else m_obj.get("holdout_mean")
                if val is None:
                    val = m_obj.get("all_mean")
                if isinstance(val, (int, float)) and math.isfinite(val):
                    by_method.setdefault(str(m_obj["method"]), []).append((float(val), m_obj))
        for m, entries in by_method.items():
            mean_v = float(np.mean([e[0] for e in entries]))
            ref_obj = entries[0][1]
            if m == "expert_equal_history":
                expert_val = mean_v
            n_ok = sum(int(e[1].get("n_tasks_ok", 0)) for e in entries)
            rows.append(
                {
                    "method": m,
                    "label": f"{m} ({_regime_tag(str(ref_obj.get('regime', 'R2_static')))}, n={n_ok})",
                    "value": mean_v,
                    "category": classify_paradigm(m, ref_obj),
                }
            )

    rows.sort(key=lambda r: float(r["value"]), reverse=True)
    if max_methods is not None and len(rows) > max_methods:
        # Preserve top methods + expert_equal_history + evo milestones + bottom control
        keep = list(rows[: max_methods - 2])
        seen = {r["label"] for r in keep}
        for r in rows[max_methods - 2 :]:
            if r["method"] in ("expert_equal_history", "naive") or r["category"] == "evo_best":
                if r["label"] not in seen:
                    keep.append(r)
                    seen.add(r["label"])
        keep.sort(key=lambda r: float(r["value"]), reverse=True)
        rows = keep

    return rows, expert_val, is_partial


def plot_dual_domain_overview(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    gh_rows, gh_exp, gh_partial = _collect_domain_rows(
        summary, "greenhouse.wide.climate@2", split="train", include_milestones=True, max_methods=20
    )
    mc_rows, mc_exp, mc_partial = _collect_domain_rows(
        summary, "microcosm.community@1", split="train", include_milestones=True, max_methods=22
    )
    if not gh_rows and not mc_rows:
        return None

    fig_h = max(6.8, 0.36 * max(len(gh_rows), len(mc_rows), 10) + 2.6)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.0, fig_h), dpi=220)

    syn_tag = " [SYNTHETIC SMOKE]" if summary.get("synthetic_smoke") else ""
    if lang == "zh":
        fig.suptitle(f"EcologyRSI-DSH (ecogym) 双域外部基线四轨公平对比总览{syn_tag}", fontsize=14.5, fontweight="bold", y=0.972)
        sub_txt = "严格同划分零泄漏评测（model_selection · 有界对称 RMSE 技能，越高越好）"
        gh_title = "A. 温室气候（greenhouse.wide.climate@2）" + (" [冒烟/子集]" if gh_partial else " · 8 训练隔间")
        mc_title = "B. 微宇宙群落（microcosm.community@1）" + (" [冒烟/子集]" if mc_partial else " · 8 训练工况")
        xlabel = "有界对称 RMSE 相对技能"
    else:
        fig.suptitle(f"EcologyRSI-DSH (ecogym) Dual-Domain Four-Track Baseline Overview{syn_tag}", fontsize=14.5, fontweight="bold", y=0.972)
        sub_txt = "Zero-leakage evaluation on model_selection (bounded symmetric RMSE skill, higher is better)"
        gh_title = "A. Greenhouse Climate (greenhouse.wide.climate@2)" + (" [Smoke/Subset]" if gh_partial else " · 8 Train Compartments")
        mc_title = "B. Microcosm Community (microcosm.community@1)" + (" [Smoke/Subset]" if mc_partial else " · 8 Train Conditions")
        xlabel = "Bounded Symmetric RMSE Skill"

    fig.text(0.5, 0.935, sub_txt, ha="center", va="center", fontsize=10.0, color="#475569")

    _draw_bars(
        ax_l,
        gh_rows,
        expert_val=gh_exp,
        expert_label=(f"expert_eq ({gh_exp:+.4f})" if gh_exp is not None else None),
    )
    ax_l.set_title(gh_title, fontsize=11.4, fontweight="bold", pad=11, loc="left")
    ax_l.set_xlabel(xlabel, fontsize=9.6, labelpad=7)

    _draw_bars(
        ax_r,
        mc_rows,
        expert_val=mc_exp,
        expert_label=(f"expert_eq ({mc_exp:+.4f})" if mc_exp is not None else None),
    )
    ax_r.set_title(mc_title, fontsize=11.4, fontweight="bold", pad=11, loc="left")
    ax_r.set_xlabel(xlabel, fontsize=9.6, labelpad=7)

    _add_shared_legend(fig, lang=lang, y=0.012)
    plt.subplots_adjust(left=0.17, right=0.985, top=0.885, bottom=0.13, wspace=0.44)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_greenhouse_fair(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    left_rows, exp_tr, is_partial = _collect_domain_rows(
        summary, "greenhouse.wide.climate@2", split="train", include_milestones=True
    )
    right_rows, exp_ho, _ = _collect_domain_rows(
        summary, "greenhouse.wide.climate@2", split="holdout", include_milestones=True
    )
    if not left_rows and not right_rows:
        return None

    n_max = max(len(left_rows), len(right_rows), 8)
    fig_h = max(7.0, 0.36 * n_max + 2.8)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.6, fig_h), dpi=220, gridspec_kw={"width_ratios": [1.12, 1.0]})

    syn_tag = " [SYNTHETIC SMOKE]" if summary.get("synthetic_smoke") else ""
    if lang == "zh":
        fig.suptitle(f"温室气候（greenhouse.wide.climate@2）四轨基线公平对比{syn_tag}", fontsize=14.5, fontweight="bold", y=0.974)
        sub_txt = "左图：训练隔间（圆点 2018 黄瓜 · 菱形 2019 番茄）；右图：留出隔间（Sonoma + IUACAAS，仅含实测留出方法）"
        l_title = "A. 训练隔间均分" + (" [冒烟/子集]" if is_partial else "（8 训练隔间）")
        r_title = "B. 留出隔间泛化（Sonoma + IUACAAS）"
        l_xl = "对称 RMSE 相对技能（● 2018 黄瓜 · ◆ 2019 番茄）"
        r_xl = "对称 RMSE 相对技能（● Sonoma · ◆ IUACAAS）"
        dot_specs = (("ds18", "o", "#0F172A", "2018 黄瓜"), ("ds19", "D", "#059669", "2019 番茄"))
    else:
        fig.suptitle(f"Greenhouse Climate (greenhouse.wide.climate@2) Four-Track Fair Comparison{syn_tag}", fontsize=14.5, fontweight="bold", y=0.974)
        sub_txt = "Left: Train split (circles = 2018 cucumber, diamonds = 2019 tomato); Right: Unseen Holdout split (train-only milestones excluded)"
        l_title = "A. Train Split Mean" + (" [Smoke/Subset]" if is_partial else " (8 Train Compartments)")
        r_title = "B. Holdout Generalization (Sonoma + IUACAAS)"
        l_xl = "Bounded Symmetric RMSE Skill (circle: 2018 cucumber, diamond: 2019 tomato)"
        r_xl = "Bounded Symmetric RMSE Skill (circle: Sonoma, diamond: IUACAAS)"
        dot_specs = (("ds18", "o", "#0F172A", "2018 Cucumber"), ("ds19", "D", "#059669", "2019 Tomato"))

    fig.text(0.5, 0.94, sub_txt, ha="center", va="center", fontsize=9.8, color="#475569")

    _draw_bars(
        ax_l,
        left_rows,
        expert_val=exp_tr,
        expert_label=(f"expert_eq ({exp_tr:+.4f})" if exp_tr is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    ax_l.set_title(l_title, fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_l.set_xlabel(l_xl, fontsize=9.2, labelpad=7)

    _draw_bars(
        ax_r,
        right_rows,
        expert_val=exp_ho,
        expert_label=(f"expert_eq ({exp_ho:+.4f})" if exp_ho is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    ax_r.set_title(r_title, fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_r.set_xlabel(r_xl, fontsize=9.2, labelpad=7)

    dot_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=6.2, markerfacecolor="#0F172A", markeredgecolor="#FFFFFF", label=dot_specs[0][3]),
        mlines.Line2D([], [], color="none", marker="D", markersize=5.8, markerfacecolor="#059669", markeredgecolor="#FFFFFF", label=dot_specs[1][3]),
    ]
    _add_shared_legend(fig, lang=lang, extra_handles=dot_handles, y=0.012)
    plt.subplots_adjust(left=0.175, right=0.985, top=0.892, bottom=0.12, wspace=0.42)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_microcosm_fair(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    left_rows, exp_tr, is_partial = _collect_domain_rows(
        summary, "microcosm.community@1", split="train", include_milestones=True
    )
    right_rows, exp_ho, _ = _collect_domain_rows(
        summary, "microcosm.community@1", split="holdout", include_milestones=True
    )
    if not left_rows and not right_rows:
        return None

    n_max = max(len(left_rows), len(right_rows), 10)
    fig_h = max(7.0, 0.35 * n_max + 2.8)
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(19.8, fig_h), dpi=220, gridspec_kw={"width_ratios": [1.10, 1.0]}
    )

    if lang == "zh":
        fig.suptitle("微宇宙群落（microcosm.community@1）四轨基线公平对比", fontsize=14.5, fontweight="bold", y=0.975)
        sub_txt = "左图：训练工况（● B1 3 训 · ◆ B2 5 训）；右图：留出工况（● B1 1 留出 · ◆ B2 3 留出，仅含实测留出方法）"
        l_title = "A. 训练工况均分" + (" [冒烟/子集]" if is_partial else "（8 训练工况）")
        r_title = "B. 留出工况泛化（4 未见留出工况）"
        l_xl = "有界对称 RMSE 相对技能（● Block 1 · ◆ Block 2）"
        r_xl = "有界对称 RMSE 相对技能（● B1 留出 · ◆ B2 留出）"
        dot_specs = (("b1", "o", "#1D4ED8", "Block 1"), ("b2", "D", "#059669", "Block 2"))
    else:
        fig.suptitle("Microcosm Community (microcosm.community@1) Four-Track Fair Comparison", fontsize=14.5, fontweight="bold", y=0.975)
        sub_txt = "Left: Train split (circles = Block 1, diamonds = Block 2); Right: Unseen Holdout split (4 conditions, train-only milestones excluded)"
        l_title = "A. Train Split Mean" + (" [Smoke/Subset]" if is_partial else " (8 Train Conditions)")
        r_title = "B. Holdout Generalization (4 Unseen Conditions)"
        l_xl = "Bounded Symmetric RMSE Skill (circle: Block 1, diamond: Block 2)"
        r_xl = "Bounded Symmetric RMSE Skill (circle: B1 holdout, diamond: B2 holdout)"
        dot_specs = (("b1", "o", "#1D4ED8", "Block 1"), ("b2", "D", "#059669", "Block 2"))

    fig.text(0.5, 0.942, sub_txt, ha="center", va="center", fontsize=9.8, color="#475569")

    _draw_bars(
        ax_l,
        left_rows,
        expert_val=exp_tr,
        expert_label=(f"expert_eq ({exp_tr:+.4f})" if exp_tr is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    ax_l.set_title(l_title, fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_l.set_xlabel(l_xl, fontsize=9.2, labelpad=7)

    _draw_bars(
        ax_r,
        right_rows,
        expert_val=exp_ho,
        expert_label=(f"expert_eq ({exp_ho:+.4f})" if exp_ho is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    ax_r.set_title(r_title, fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_r.set_xlabel(r_xl, fontsize=9.2, labelpad=7)

    extra_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=6.2, markerfacecolor="#1D4ED8", markeredgecolor="#FFFFFF", label=dot_specs[0][3]),
        mlines.Line2D([], [], color="none", marker="D", markersize=5.8, markerfacecolor="#059669", markeredgecolor="#FFFFFF", label=dot_specs[1][3]),
    ]
    _add_shared_legend(fig, lang=lang, extra_handles=extra_handles, y=0.010)
    plt.subplots_adjust(left=0.175, right=0.985, top=0.895, bottom=0.12, wspace=0.42)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_plots(
    summary_json: str | Path,
    out_dir: str | Path,
    *,
    lang: str = "auto",
) -> dict[str, Any]:
    """Generate all applicable charts from ``benchmark_summary.json`` cleanly without KeyError."""
    font_used, eff_lang = _configure_matplotlib(lang=lang)
    summary = _load_summary(Path(summary_json))
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for fn, fname in (
        (plot_dual_domain_overview, "benchmark-dual-domain-overview.png"),
        (plot_greenhouse_fair, "benchmark-greenhouse-fair.png"),
        (plot_microcosm_fair, "benchmark-microcosm-fair.png"),
    ):
        res = fn(summary, out_root / fname, lang=eff_lang)
        if res is not None:
            written.append(str(res))

    return {"font": font_used, "lang": eff_lang, "plots": written}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate EcologyRSI-DSH fair benchmark comparison charts.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--lang", choices=("auto", "en", "zh"), default="auto", help="Chart language (auto uses EN on Linux/Colab without CJK fonts).")
    args = parser.parse_args(argv)

    info = generate_all_plots(args.summary_json, args.out_dir, lang=args.lang)
    print(f"[plot-benchmarks] font={info['font']} lang={info['lang']} plots={len(info['plots'])}")
    for p in info["plots"]:
        fp = Path(p)
        print(f"  wrote {fp} ({fp.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
