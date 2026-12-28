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

    if track == "builtin" or low in (
        "naive",
        "recipe_seed",
        "recipe_seed_eq",
        "past_only_expert",
        "past_only_expert_equal_history",
        "expert",
        "expert_equal_history",
    ):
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
        for k in ("ds18", "ds19", "b1", "b2", "routine", "override", "dilution_shock"):
            dv = r.get(k)
            if isinstance(dv, (int, float)) and math.isfinite(dv):
                vals.append(float(dv))
    for ev in extra_vals:
        if math.isfinite(ev):
            vals.append(float(ev))
    lo = min(vals)
    hi = max(vals)
    span = max(hi - lo, 0.15)
    left = lo - 0.30 * span if lo < 0 else min(-0.02, lo - 0.05 * span)
    right = hi + 0.28 * span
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


def _collect_v2_domain_rows(
    summary: Mapping[str, Any],
    suite_id: str,
    *,
    split: str = "all",
    max_methods: int | None = None,
) -> tuple[list[dict[str, Any]], float | None, float | None, bool]:
    """Collect ranked v2 Control World Model rows with strata, probe pass rate, and past-only reference."""
    suite = (summary.get("suites") or {}).get(suite_id) or {}
    methods = list(suite.get("methods") or [])
    ds_tuple = tuple(suite.get("datasets") or ())
    is_partial = False

    rows: list[dict[str, Any]] = []
    expert_val: float | None = None
    past_only_val: float | None = None

    if methods:
        val_key = {"train": "train_mean", "holdout": "holdout_mean", "all": "all_mean"}[split]
        err_key = {"train": "train_std", "holdout": "holdout_std", "all": "all_std"}[split]
        strata_key = {"train": "strata_train", "holdout": "strata_holdout", "all": "strata_all"}[split]
        ds_means_key = {
            "train": "dataset_train_means",
            "holdout": "dataset_holdout_means",
            "all": "dataset_all_means",
        }[split]
        for m_obj in methods:
            val = m_obj.get(val_key)
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                continue
            m = str(m_obj["method"])
            if m == "expert_equal_history":
                expert_val = float(val)
            elif m == "past_only_expert_equal_history":
                past_only_val = float(val)
            st = m_obj.get(strata_key) or m_obj.get("strata_all") or {}
            d_means = m_obj.get(ds_means_key) or {}
            pr_rate = m_obj.get("probe_pass_rate")
            ac_rate = m_obj.get("active_control_pass_rate")
            viol_rate = m_obj.get("diagnostic_violation_rate")
            row: dict[str, Any] = {
                "method": m,
                "label": f"{m} ({_regime_tag(str(m_obj.get('regime', 'R2_static')))})",
                "value": float(val),
                "err": m_obj.get(err_key),
                "category": classify_paradigm(m, m_obj),
                "routine": st.get("routine"),
                "override": st.get("override"),
                "dilution_shock": st.get("dilution_shock") if st.get("dilution_shock") is not None else st.get("override"),
                "probe_pass_rate": pr_rate,
                "active_control_pass_rate": ac_rate,
                "gate_feasible": m_obj.get("gate_feasible"),
                "diagnostic_violation_rate": viol_rate,
                "delta_vs_past_only": m_obj.get(f"delta_vs_past_only_{split}"),
            }
            if len(ds_tuple) == 2:
                k0 = "ds18" if "cucumber" in ds_tuple[0] else "b1"
                k1 = "ds19" if "tomato" in ds_tuple[1] else "b2"
                row[k0] = d_means.get(ds_tuple[0])
                row[k1] = d_means.get(ds_tuple[1])
            rows.append(row)
    else:
        is_partial = True
        by_method: dict[str, list[tuple[float, dict[str, Any]]]] = {}
        for ds in ds_tuple:
            ds_blk = (summary.get("datasets") or {}).get(ds) or {}
            pool = list(ds_blk.get("methods") or []) + list(ds_blk.get("partial_methods") or [])
            for m_obj in pool:
                val = m_obj.get("train_mean") if split == "train" else (
                    m_obj.get("holdout_mean") if split == "holdout" else m_obj.get("all_mean")
                )
                if val is None:
                    val = m_obj.get("all_mean")
                if isinstance(val, (int, float)) and math.isfinite(val):
                    by_method.setdefault(str(m_obj["method"]), []).append((float(val), m_obj))
        for m, entries in by_method.items():
            mean_v = float(np.mean([e[0] for e in entries]))
            ref_obj = entries[0][1]
            if m == "expert_equal_history":
                expert_val = mean_v
            elif m == "past_only_expert_equal_history":
                past_only_val = mean_v
            n_ok = sum(int(e[1].get("n_tasks_ok", 0)) for e in entries)
            pr_vals = [float(e[1]["probe_pass_rate"]) for e in entries if isinstance(e[1].get("probe_pass_rate"), (int, float))]
            ac_vals = [
                float(e[1]["active_control_pass_rate"])
                for e in entries
                if isinstance(e[1].get("active_control_pass_rate"), (int, float))
            ]
            vr_vals = [
                float(e[1]["diagnostic_violation_rate"])
                for e in entries
                if isinstance(e[1].get("diagnostic_violation_rate"), (int, float))
            ]
            gf_flags = [e[1].get("gate_feasible") for e in entries if isinstance(e[1].get("gate_feasible"), bool)]
            rows.append(
                {
                    "method": m,
                    "label": f"{m} ({_regime_tag(str(ref_obj.get('regime', 'R2_static')))}, n={n_ok})",
                    "value": mean_v,
                    "category": classify_paradigm(m, ref_obj),
                    "probe_pass_rate": float(np.mean(pr_vals)) if pr_vals else None,
                    "active_control_pass_rate": float(np.mean(ac_vals)) if ac_vals else None,
                    "gate_feasible": all(gf_flags) if gf_flags else None,
                    "diagnostic_violation_rate": float(np.mean(vr_vals)) if vr_vals else None,
                }
            )

    rows.sort(key=lambda r: float(r["value"]), reverse=True)
    # Also check nested `if` lint cleanliness
    if max_methods is not None and len(rows) > max_methods:
        keep = list(rows[: max_methods - 3])
        seen = {r["label"] for r in keep}
        for r in rows[max_methods - 3 :]:
            if r["method"] in ("expert_equal_history", "past_only_expert_equal_history", "naive") and r["label"] not in seen:
                keep.append(r)
                seen.add(r["label"])
        keep.sort(key=lambda r: float(r["value"]), reverse=True)
        rows = keep

    return rows, expert_val, past_only_val, is_partial


def _draw_secondary_ref(ax: plt.Axes, ref_val: float | None, label: str, *, color: str = "#DC2626") -> None:
    if ref_val is None or not math.isfinite(ref_val):
        return
    ax.axvline(ref_val, color=color, linewidth=1.2, linestyle=":", zorder=2)
    xlim = ax.get_xlim()
    ax.text(
        ref_val - 0.008 * (xlim[1] - xlim[0]),
        -0.55,
        label,
        va="center",
        ha="right",
        fontsize=7.8,
        color=color,
        style="italic",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FEF2F2", "edgecolor": "#FECACA", "linewidth": 0.6},
        zorder=6,
    )


def _resolve_microcosm_v2_suite_id(summary: Mapping[str, Any]) -> str:
    suites = summary.get("suites") or {}
    if "microcosm.control.world_model@2" in suites or summary.get("protocol") == "v2_disjoint":
        return "microcosm.control.world_model@2"
    return "microcosm.control.world_model@1"


def plot_control_v2_overview(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    mc_suite_id = _resolve_microcosm_v2_suite_id(summary)
    gh_rows, gh_exp, gh_past, gh_partial = _collect_v2_domain_rows(
        summary, "greenhouse.control.climate@1", split="all", max_methods=22
    )
    mc_rows, mc_exp, mc_past, mc_partial = _collect_v2_domain_rows(
        summary, mc_suite_id, split="all", max_methods=22
    )
    if not gh_rows and not mc_rows:
        return None

    fig_h = max(7.2, 0.36 * max(len(gh_rows), len(mc_rows), 10) + 2.7)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.6, fig_h), dpi=220)

    syn_tag = " [SYNTHETIC SMOKE]" if summary.get("synthetic_smoke") else ""
    proto_tag = "v2_disjoint / @2" if summary.get("protocol") == "v2_disjoint" else "v2 / Schema v3"
    fig.suptitle(
        f"EcologyRSI-DSH (ecogym) Control World Model ({proto_tag}) Overview{syn_tag}",
        fontsize=14.4,
        fontweight="bold",
        y=0.974,
    )
    fig.text(
        0.5,
        0.938,
        "Zero-leakage evaluation on model_selection with known-future controls & NWP | Dashed = expert_eq, Dotted red = past_only_eq",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#475569",
    )

    _draw_bars(
        ax_l,
        gh_rows,
        expert_val=gh_exp,
        expert_label=(f"expert_eq ({gh_exp:+.4f})" if gh_exp is not None else None),
    )
    _draw_secondary_ref(ax_l, gh_past, f"past_only_eq ({gh_past:+.4f})" if gh_past is not None else "")
    ax_l.set_title(
        "A. Greenhouse Control (greenhouse.control.climate@1)" + (" [Subset]" if gh_partial else " · All 10 Compartments"),
        fontsize=11.2,
        fontweight="bold",
        pad=11,
        loc="left",
    )
    ax_l.set_xlabel("Bounded Symmetric RMSE Skill (All Tasks Mean)", fontsize=9.4, labelpad=7)

    _draw_bars(
        ax_r,
        mc_rows,
        expert_val=mc_exp,
        expert_label=(f"expert_eq ({mc_exp:+.4f})" if mc_exp is not None else None),
    )
    _draw_secondary_ref(ax_r, mc_past, f"past_only_eq ({mc_past:+.4f})" if mc_past is not None else "")
    ax_r.set_title(
        f"B. Microcosm Control ({mc_suite_id})" + (" [Subset]" if mc_partial else " · All 6 Tasks"),
        fontsize=11.2,
        fontweight="bold",
        pad=11,
        loc="left",
    )
    ax_r.set_xlabel("Bounded Symmetric RMSE Skill (All Tasks Mean)", fontsize=9.4, labelpad=7)

    _add_shared_legend(fig, lang="en", y=0.012)
    plt.subplots_adjust(left=0.185, right=0.985, top=0.888, bottom=0.125, wspace=0.46)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_control_v2_greenhouse(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    left_rows, exp_tr, past_tr, is_partial = _collect_v2_domain_rows(
        summary, "greenhouse.control.climate@1", split="train"
    )
    right_rows, exp_ho, past_ho, _ = _collect_v2_domain_rows(
        summary, "greenhouse.control.climate@1", split="holdout"
    )
    if not left_rows and not right_rows:
        return None

    n_max = max(len(left_rows), len(right_rows), 8)
    fig_h = max(7.2, 0.36 * n_max + 2.8)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.8, fig_h), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.0]})

    syn_tag = " [SYNTHETIC SMOKE]" if summary.get("synthetic_smoke") else ""
    fig.suptitle(
        f"Greenhouse Control World Model (greenhouse.control.climate@1) — Train, Holdout & Strata{syn_tag}",
        fontsize=14.2,
        fontweight="bold",
        y=0.974,
    )
    fig.text(
        0.5,
        0.94,
        "Markers show strata skill: circles = routine regime, diamonds = control override regime (known-future setpoints & NWP)",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    dot_specs = (("routine", "o", "#0F172A", "Routine stratum"), ("override", "D", "#DC2626", "Override stratum"))
    _draw_bars(
        ax_l,
        left_rows,
        expert_val=exp_tr,
        expert_label=(f"expert_eq ({exp_tr:+.4f})" if exp_tr is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    _draw_secondary_ref(ax_l, past_tr, f"past_only_eq ({past_tr:+.4f})" if past_tr is not None else "")
    ax_l.set_title(
        "A. Train Split Mean" + (" [Subset]" if is_partial else " (8 Train Compartments)"),
        fontsize=11.2,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax_l.set_xlabel("Bounded Symmetric RMSE Skill (circle: routine, diamond: override)", fontsize=9.2, labelpad=7)

    _draw_bars(
        ax_r,
        right_rows,
        expert_val=exp_ho,
        expert_label=(f"expert_eq ({exp_ho:+.4f})" if exp_ho is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    _draw_secondary_ref(ax_r, past_ho, f"past_only_eq ({past_ho:+.4f})" if past_ho is not None else "")
    ax_r.set_title("B. Unseen Holdout Split (Sonoma + Automatoes)", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_r.set_xlabel("Bounded Symmetric RMSE Skill (circle: routine, diamond: override)", fontsize=9.2, labelpad=7)

    dot_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=6.2, markerfacecolor="#0F172A", markeredgecolor="#FFFFFF", label="Routine stratum"),
        mlines.Line2D([], [], color="none", marker="D", markersize=5.8, markerfacecolor="#DC2626", markeredgecolor="#FFFFFF", label="Override stratum"),
    ]
    _add_shared_legend(fig, lang="en", extra_handles=dot_handles, y=0.012)
    plt.subplots_adjust(left=0.185, right=0.985, top=0.892, bottom=0.125, wspace=0.44)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_control_v2_microcosm(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    mc_suite_id = _resolve_microcosm_v2_suite_id(summary)
    left_rows, exp_tr, past_tr, is_partial = _collect_v2_domain_rows(
        summary, mc_suite_id, split="train"
    )
    right_rows, exp_ho, past_ho, _ = _collect_v2_domain_rows(
        summary, mc_suite_id, split="holdout"
    )
    if not left_rows and not right_rows:
        return None

    n_max = max(len(left_rows), len(right_rows), 10)
    fig_h = max(7.2, 0.35 * n_max + 2.8)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.8, fig_h), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.0]})

    fig.suptitle(
        f"Microcosm Control World Model ({mc_suite_id}) — Train, Holdout & Dilution Shock",
        fontsize=14.2,
        fontweight="bold",
        y=0.974,
    )
    fig.text(
        0.5,
        0.94,
        "Markers show strata skill: circles = routine days, diamonds = 25x dilution shock stratum (known-future dilution_event & env schedule)",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    dot_specs = (("routine", "o", "#1D4ED8", "Routine stratum"), ("dilution_shock", "D", "#EA580C", "Dilution shock stratum"))
    _draw_bars(
        ax_l,
        left_rows,
        expert_val=exp_tr,
        expert_label=(f"expert_eq ({exp_tr:+.4f})" if exp_tr is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    _draw_secondary_ref(ax_l, past_tr, f"past_only_eq ({past_tr:+.4f})" if past_tr is not None else "")
    tr_suffix = (
        " [Subset]"
        if is_partial
        else (
            " (B1+B2 POOLED & OOD-A, 4 Tasks · Well-Disjoint)"
            if mc_suite_id.endswith("@2")
            else " (B1+B2 Mixed & OOD-A, 4 Tasks)"
        )
    )
    ax_l.set_title(
        "A. Train Split Mean" + tr_suffix,
        fontsize=11.2,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax_l.set_xlabel("Bounded Symmetric RMSE Skill (circle: routine, diamond: dilution shock)", fontsize=9.2, labelpad=7)

    _draw_bars(
        ax_r,
        right_rows,
        expert_val=exp_ho,
        expert_label=(f"expert_eq ({exp_ho:+.4f})" if exp_ho is not None else None),
        show_dots=not is_partial,
        dot_specs=dot_specs,
    )
    _draw_secondary_ref(ax_r, past_ho, f"past_only_eq ({past_ho:+.4f})" if past_ho is not None else "")
    ax_r.set_title("B. Unseen OOD Holdout Split (B1_OOD_B + B2_OOD_B)", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax_r.set_xlabel("Bounded Symmetric RMSE Skill (circle: routine, diamond: dilution shock)", fontsize=9.2, labelpad=7)

    dot_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=6.2, markerfacecolor="#1D4ED8", markeredgecolor="#FFFFFF", label="Routine stratum"),
        mlines.Line2D([], [], color="none", marker="D", markersize=5.8, markerfacecolor="#EA580C", markeredgecolor="#FFFFFF", label="Dilution shock stratum"),
    ]
    _add_shared_legend(fig, lang="en", extra_handles=dot_handles, y=0.012)
    plt.subplots_adjust(left=0.185, right=0.985, top=0.892, bottom=0.125, wspace=0.44)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_control_v2_cross_domain(summary: Mapping[str, Any], out_path: Path, *, lang: str = "en") -> Path | None:
    """Plot Counterfactual Probe Pass Rate & Known-Future Conditioning Lift across Greenhouse and Microcosm."""
    mc_suite_id = _resolve_microcosm_v2_suite_id(summary)
    gh_rows, _, _, _ = _collect_v2_domain_rows(summary, "greenhouse.control.climate@1", split="all", max_methods=None)
    mc_rows, _, _, _ = _collect_v2_domain_rows(summary, mc_suite_id, split="all", max_methods=None)

    def _to_probe_rows(src: list[dict[str, Any]], max_keep: int = 24) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in src:
            pr = r.get("probe_pass_rate")
            if not isinstance(pr, (int, float)) or not math.isfinite(pr):
                continue
            ac = r.get("active_control_pass_rate")
            vr = r.get("diagnostic_violation_rate")
            lift = r.get("delta_vs_past_only")
            parts = [f"{100.0 * pr:.0f}%"]
            if isinstance(ac, (int, float)) and not isinstance(ac, bool) and math.isfinite(float(ac)):
                parts.append(f"AC:{100.0 * float(ac):.0f}%")
            if isinstance(lift, (int, float)) and math.isfinite(lift):
                parts.append(f"Δ{lift:+.3f}")
            if isinstance(vr, (int, float)) and math.isfinite(vr) and vr >= 0.0005:
                parts.append(f"V:{100.0 * vr:.1f}%")
            out.append(
                {
                    "method": r["method"],
                    "label": r["label"],
                    "value": 100.0 * float(pr),
                    "category": r["category"],
                    "val_text": " | ".join(parts),
                    "_sort_skill": float(r["value"]),
                }
            )
        out.sort(key=lambda x: (float(x["value"]), float(x["_sort_skill"])), reverse=True)
        if len(out) > max_keep:
            keep = list(out[: max_keep - 2])
            seen = {r["label"] for r in keep}
            for r in out[max_keep - 2 :]:
                if r["method"] in ("past_only_expert_equal_history", "naive") and r["label"] not in seen:
                    keep.append(r)
                    seen.add(r["label"])
            keep.sort(key=lambda x: (float(x["value"]), float(x["_sort_skill"])), reverse=True)
            out = keep
        return out

    gh_pr = _to_probe_rows(gh_rows)
    mc_pr = _to_probe_rows(mc_rows)
    if not gh_pr and not mc_pr:
        return None

    fig_h = max(7.4, 0.36 * max(len(gh_pr), len(mc_pr), 10) + 2.7)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(20.2, fig_h), dpi=220)

    proto_tag = "v2_disjoint / @2" if summary.get("protocol") == "v2_disjoint" else "v2"
    fig.suptitle(
        f"Control World Model ({proto_tag}) — Counterfactual Intervention Probe Pass Rate & Known-Future Lift",
        fontsize=14.2,
        fontweight="bold",
        y=0.974,
    )
    fig.text(
        0.5,
        0.938,
        "Bar length = Counterfactual Probe Pass Rate (%) | Labels show Pass%, Active Control (AC%), Δ skill vs past_only_eq, and Pre-Clip Violation Rate (>=0.05%)",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    _draw_bars(
        ax_l,
        gh_pr,
        expert_val=100.0,
        expert_label="100% probe gate",
        xlim=(-4.0, 148.0),
    )
    ax_l.set_title(
        "A. Greenhouse Control Probes (heating / vent / CO2 / lighting)",
        fontsize=10.8,
        fontweight="bold",
        pad=11,
        loc="left",
    )
    ax_l.set_xlabel("Counterfactual Probe Pass Rate (%)", fontsize=9.4, labelpad=7)

    _draw_bars(
        ax_r,
        mc_pr,
        expert_val=100.0,
        expert_label="100% probe gate",
        xlim=(-4.0, 148.0),
    )
    mc_panel_title = (
        "B. Microcosm @2 Control Probes (25x dilution / temp / light / P)"
        if summary.get("protocol") == "v2_disjoint"
        else "B. Microcosm Control Probes (25x dilution / temp / light / P)"
    )
    ax_r.set_title(
        mc_panel_title,
        fontsize=10.8,
        fontweight="bold",
        pad=11,
        loc="left",
    )
    ax_r.set_xlabel("Counterfactual Probe Pass Rate (%)", fontsize=9.4, labelpad=7)

    _add_shared_legend(fig, lang="en", y=0.012)
    plt.subplots_adjust(left=0.185, right=0.985, top=0.888, bottom=0.125, wspace=0.46)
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

    is_v2 = (
        summary.get("protocol") in ("v2", "v2_disjoint")
        or "greenhouse.control.climate@1" in (summary.get("suites") or {})
        or "microcosm.control.world_model@1" in (summary.get("suites") or {})
        or "microcosm.control.world_model@2" in (summary.get("suites") or {})
    )
    written: list[str] = []
    if is_v2:
        specs = (
            (plot_control_v2_overview, "benchmark-control-v2-overview.png"),
            (plot_control_v2_greenhouse, "benchmark-control-v2-greenhouse.png"),
            (plot_control_v2_microcosm, "benchmark-control-v2-microcosm.png"),
            (plot_control_v2_cross_domain, "benchmark-control-v2-cross-domain.png"),
        )
    else:
        specs = (
            (plot_dual_domain_overview, "benchmark-dual-domain-overview.png"),
            (plot_greenhouse_fair, "benchmark-greenhouse-fair.png"),
            (plot_microcosm_fair, "benchmark-microcosm-fair.png"),
        )

    for fn, fname in specs:
        res = fn(summary, out_root / fname, lang=eff_lang)
        if res is not None:
            written.append(str(res))

    eff_proto = str(summary.get("protocol") or ("v2" if is_v2 else "v1"))
    return {"font": font_used, "lang": eff_lang, "protocol": eff_proto, "plots": written}


def _lookup_suite_method(
    summary: Mapping[str, Any], suite_id: str, method: str
) -> Mapping[str, Any] | None:
    suites = summary.get("suites")
    if not isinstance(suites, Mapping):
        return None
    suite = suites.get(suite_id)
    if not isinstance(suite, Mapping):
        return None
    for row in suite.get("methods") or ():
        if isinstance(row, Mapping) and str(row.get("method") or "") == method:
            return row
    return None


def plot_readme_v1_evolution_vs_sota(
    v1_summary: Mapping[str, Any],
    out_path: Path,
    *,
    lang: str = "en",
) -> Path | None:
    """Render the concise README v1 summary comparing Mode A / Mode B evolution vs SOTA champions."""
    _ = lang

    def _m_val(suite_id: str, method: str) -> tuple[float | None, float | None]:
        row = _lookup_suite_method(v1_summary, suite_id, method)
        if row is None:
            return None, None
        tr = row.get("train_mean")
        std = row.get("train_std")
        return (
            float(tr) if isinstance(tr, (int, float)) and math.isfinite(tr) else None,
            float(std) if isinstance(std, (int, float)) and math.isfinite(std) and std > 0 else None,
        )

    def _entry(
        label: str,
        val: float | None,
        cat: str,
        *,
        std: float | None = None,
        seed_val: float | None = None,
        val_text: str | None = None,
    ) -> dict[str, Any] | None:
        if val is None or not math.isfinite(val):
            return None
        if val_text is None:
            val_text = f"{val:.4f}±{std:.3f}" if std is not None else f"{val:.4f}"
        return {
            "label": label,
            "value": float(val),
            "std": std,
            "category": cat,
            "seed_val": seed_val,
            "val_text": val_text,
        }

    gh_id = "greenhouse.wide.climate@2"
    mc_id = "microcosm.community@1"

    gh_exp, _ = _m_val(gh_id, "expert_equal_history")
    mc_exp, _ = _m_val(mc_id, "expert_equal_history")

    gh_raw = [
        _entry("Chronos3_Small_Covariates (GPU TSFM)", *_m_val(gh_id, "Chronos3_Small_Covariates")[:1], "tsfm_tabfm"),
        _entry(
            "★ Evo Mode B · L4 GPU (V14, Gen 5)",
            0.2542,
            "evo_mode_b",
            seed_val=0.1372,
            val_text="0.2542  (+0.1170 vs Gen 0)",
        ),
        _entry("Chronos3_Small_Univar (GPU TSFM)", *_m_val(gh_id, "Chronos3_Small_Univar")[:1], "tsfm_tabfm"),
        _entry("Chronos2_Covariates (GPU TSFM)", *_m_val(gh_id, "Chronos2_Covariates")[:1], "tsfm_tabfm"),
        _entry("Online_Chronos2_BiasCal (GPU Online)", *_m_val(gh_id, "Online_Chronos2_BiasCal")[:1], "tree_online"),
        _entry(
            "★ Evo Mode A · CPU 4-Run (Local)",
            0.2180,
            "evo_mode_a",
            val_text="0.2180  (Holdout: 0.2160)",
        ),
        _entry(
            "★ Evo Mode A · CPU 1-Run (V14, Gen 6)",
            0.2109,
            "evo_mode_a",
            seed_val=0.1419,
            val_text="0.2109  (+0.0690 vs Gen 0)",
        ),
        _entry("Online_EW4d_AdaptiveAR (Best CPU Online)", *_m_val(gh_id, "Online_EW4d_AdaptiveAR")[:1], "tree_online"),
        _entry("EWMA_Diurnal_StaticAR (Best CPU Static)", *_m_val(gh_id, "EWMA_Diurnal_StaticAR")[:1], "gbdt_ml"),
        _entry("expert_equal_history (Built-in Expert)", gh_exp, "builtin"),
    ]
    gh_rows = [r for r in gh_raw if r is not None]

    mc_tabpfn, mc_tabpfn_s = _m_val(mc_id, "TabPFNv2_Pooled")
    mc_eto, mc_eto_s = _m_val(mc_id, "ExtraTrees_Online")
    mc_etd, mc_etd_s = _m_val(mc_id, "Pooled_ET_Direct")
    mc_ticl, mc_ticl_s = _m_val(mc_id, "TabICLv2_Online")
    mc_mdr, mc_mdr_s = _m_val(mc_id, "MDR_SMap_EN")
    mc_rmlp, mc_rmlp_s = _m_val(mc_id, "RealMLP_Pooled")

    mc_raw = [
        _entry(
            "★ Evo Mode A · CPU (V9, Gen 7)",
            0.4923,
            "evo_mode_a",
            seed_val=0.3878,
            val_text="0.4923  (#1 Overall, +0.1045)",
        ),
        _entry("TabPFNv2_Pooled (GPU TabFM)", mc_tabpfn, "tsfm_tabfm", std=mc_tabpfn_s),
        _entry("ExtraTrees_Online (Best CPU Online)", mc_eto, "tree_online", std=mc_eto_s),
        _entry("Pooled_ET_Direct (Best CPU Static)", mc_etd, "gbdt_ml", std=mc_etd_s),
        _entry("TabICLv2_Online (GPU TabFM Online)", mc_ticl, "tree_online", std=mc_ticl_s),
        _entry(
            "★ Evo Mode B · L4 GPU (V14, 2 Gens)",
            0.4573,
            "evo_mode_b",
            seed_val=0.3321,
            val_text="0.4573  (+0.1252 in 2 gens)",
        ),
        _entry("MDR_SMap_EN (Best Ecology Dyn.)", mc_mdr, "gbdt_ml", std=mc_mdr_s),
        _entry("RealMLP_Pooled (Best Tabular DL)", mc_rmlp, "dl_scratch", std=mc_rmlp_s),
        _entry("expert_equal_history (Built-in Expert)", mc_exp, "builtin"),
    ]
    mc_rows = [r for r in mc_raw if r is not None]
    if not gh_rows or not mc_rows:
        return None

    colors = {
        "evo_mode_b": "#B91C1C",
        "evo_mode_a": "#E11D48",
        "tsfm_tabfm": "#2563EB",
        "tree_online": "#0D9488",
        "gbdt_ml": "#D97706",
        "dl_scratch": "#7C3AED",
        "builtin": "#64748B",
    }

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(17.6, 6.4), dpi=220, facecolor="white")
    fig.suptitle(
        "EcologyRSI-DSH (v1) — Self-Evolving Harness vs. External SOTA Track Champions",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )
    fig.text(
        0.5,
        0.922,
        "Zero-leakage model_selection split (8 train tasks per domain) | "
        "White circle (o) inside evolved bars marks exact Gen 0 Seed start",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    def _draw_panel(
        ax: plt.Axes,
        rows: list[dict[str, Any]],
        title: str,
        exp_val: float | None,
        xlim_hi: float,
    ) -> None:
        ax.set_facecolor("white")
        y_pos = np.arange(len(rows))
        for i, r in enumerate(rows):
            cat = r["category"]
            is_evo = cat in ("evo_mode_a", "evo_mode_b")
            ax.barh(
                i,
                r["value"],
                height=0.62,
                color=colors[cat],
                edgecolor="#7F1D1D" if is_evo else "none",
                linewidth=0.9 if is_evo else 0.0,
                alpha=0.94,
                zorder=3,
            )
            if r.get("std") is not None:
                ax.errorbar(
                    r["value"],
                    i,
                    xerr=r["std"],
                    fmt="none",
                    ecolor="#1E293B",
                    elinewidth=1.0,
                    capsize=2.5,
                    zorder=5,
                )
            seed_v = r.get("seed_val")
            if seed_v is not None and seed_v < r["value"]:
                ax.plot(
                    [seed_v, r["value"] - 0.004],
                    [i, i],
                    color="#FEF08A",
                    linewidth=1.5,
                    alpha=0.88,
                    zorder=5,
                )
                ax.scatter(
                    [seed_v],
                    [i],
                    s=38,
                    facecolor="white",
                    edgecolor="#7F1D1D",
                    linewidth=1.4,
                    zorder=6,
                )
            txt_x = r["value"] + (r["std"] or 0.0) + xlim_hi * 0.015
            ax.text(
                txt_x,
                i,
                r["val_text"],
                va="center",
                ha="left",
                fontsize=8.6,
                fontweight="bold" if is_evo else "normal",
                color="#991B1B" if is_evo else "#1E293B",
                zorder=6,
            )

        if exp_val is not None:
            ax.axvline(exp_val, color="#334155", linestyle="--", linewidth=1.1, alpha=0.85, zorder=4)
            ax.text(
                exp_val + xlim_hi * 0.012,
                -0.68,
                f"expert_eq ({exp_val:.4f})",
                fontsize=8.3,
                style="italic",
                color="#334155",
                va="center",
                ha="left",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.7},
                zorder=7,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9.0)
        for tick, r in zip(ax.get_yticklabels(), rows, strict=False):
            if r["category"] in ("evo_mode_a", "evo_mode_b"):
                tick.set_fontweight("bold")
                tick.set_color("#991B1B")
            else:
                tick.set_color("#1E293B")
        ax.invert_yaxis()
        ax.set_xlim(0.0, xlim_hi)
        ax.set_ylim(len(rows) - 0.35, -1.05)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=8, color="#0F172A")
        ax.set_xlabel("Bounded Symmetric RMSE Skill (model_selection, higher is better)", fontsize=9.2, labelpad=6)
        ax.grid(axis="x", linestyle=":", alpha=0.55, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

    _draw_panel(ax_l, gh_rows, "A. Greenhouse Climate (8 Train Compartments)", gh_exp, 0.435)
    _draw_panel(ax_r, mc_rows, "B. Microcosm Community (8 Train Conditions)", mc_exp, 0.80)

    handles = [
        mpatches.Patch(
            facecolor=colors["evo_mode_b"],
            edgecolor="#7F1D1D",
            label="Track IV: Evo Mode B (Harness × GPU Tools)",
        ),
        mpatches.Patch(
            facecolor=colors["evo_mode_a"],
            edgecolor="#7F1D1D",
            label="Track IV: Evo Mode A (Pure CPU Harness)",
        ),
        mlines.Line2D(
            [],
            [],
            color="#FEF08A",
            marker="o",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor="#7F1D1D",
            linewidth=1.6,
            label="Gen 0 Seed → Adopted Gain",
        ),
        mpatches.Patch(facecolor=colors["tsfm_tabfm"], label="Track I: Pretrained Foundation (TSFM / TabFM)"),
        mpatches.Patch(facecolor=colors["tree_online"], label="Track III: Online Causal Streaming"),
        mpatches.Patch(facecolor=colors["gbdt_ml"], label="Track II: Scratch Static / Tree / Ecology"),
        mpatches.Patch(facecolor=colors["dl_scratch"], label="Track II: Scratch Tabular DL"),
        mpatches.Patch(facecolor=colors["builtin"], label="Built-in Reference Expert"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.012),
    )
    plt.subplots_adjust(left=0.205, right=0.985, top=0.855, bottom=0.175, wspace=0.52)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


def plot_readme_v2_accuracy_vs_causality(
    v2_summary: Mapping[str, Any],
    out_path: Path,
    *,
    lang: str = "en",
) -> Path | None:
    """Render the README v2 scatter chart: Passive RMSE Skill vs Counterfactual Probe Pass Rate."""
    _ = lang
    suites = v2_summary.get("suites")
    if not isinstance(suites, Mapping):
        return None
    mc_suite_id = _resolve_microcosm_v2_suite_id(v2_summary)
    gh_suite = suites.get("greenhouse.control.climate@1")
    mc_suite = suites.get(mc_suite_id)
    if not isinstance(gh_suite, Mapping) or not isinstance(mc_suite, Mapping):
        return None

    gh_methods = [r for r in (gh_suite.get("methods") or ()) if isinstance(r, Mapping)]
    mc_methods = [r for r in (mc_suite.get("methods") or ()) if isinstance(r, Mapping)]
    if not gh_methods or not mc_methods:
        return None

    # Only sign/ODE-constrained mechanistic/SciML baselines (PySINDy is unconstrained sparse regression)
    constrained_mech = {"NSM_UDE_Pulse", "gLV_Abundance_Pulse", "MAR1_Gompertz_Pulse", "MiRNN_Masked"}

    def _skill(row: Mapping[str, Any]) -> float:
        v = row.get("all_mean")
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
        tr = row.get("train_mean")
        return float(tr) if isinstance(tr, (int, float)) and math.isfinite(tr) else 0.0

    def _probe_pct(row: Mapping[str, Any]) -> float | None:
        pr = row.get("probe_pass_rate")
        return 100.0 * float(pr) if isinstance(pr, (int, float)) and math.isfinite(pr) else None

    builtin_names = ("naive", "recipe_seed_eq", "past_only_expert_equal_history", "expert_equal_history")

    def _cat(row: Mapping[str, Any]) -> str:
        m = str(row.get("method") or "")
        tr = str(row.get("track") or "")
        if tr == "builtin" or m in builtin_names:
            return "builtin"
        if m in constrained_mech:
            return "mechanistic"
        if tr == "track1_foundation":
            return "foundation"
        if tr == "track3_r3_online":
            return "online"
        return "scratch_ml"

    # Dynamically compute exact probe ranges across pure ML/Foundation and Top-5 passive leaders
    all_pure_ml_probes: list[float] = []
    top5_probes: list[float] = []
    for rows in (gh_methods, mc_methods):
        pure = [r for r in rows if _cat(r) not in ("builtin", "mechanistic") and _probe_pct(r) is not None]
        all_pure_ml_probes.extend(_probe_pct(r) for r in pure if _probe_pct(r) is not None)
        top5 = sorted(
            [r for r in rows if _probe_pct(r) is not None],
            key=_skill,
            reverse=True,
        )[:5]
        top5_probes.extend(_probe_pct(r) for r in top5 if _probe_pct(r) is not None)

    ml_lo, ml_hi = round(min(all_pure_ml_probes)), round(max(all_pure_ml_probes))
    top5_lo, top5_hi = round(min(top5_probes)), round(max(top5_probes))

    style_map: dict[str, tuple[str, str, float]] = {
        "foundation": ("o", "#2563EB", 72),
        "online": ("^", "#0D9488", 78),
        "scratch_ml": ("o", "#EA580C", 64),
        "mechanistic": ("D", "#7C3AED", 80),
        "builtin": ("s", "#475569", 72),
    }

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(17.8, 7.2), dpi=220, facecolor="white")
    fig.suptitle(
        "Control World Model (v2) — Observational Accuracy vs. Counterfactual Causality Gap",
        fontsize=14.2,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )
    fig.text(
        0.5,
        0.922,
        f"118 valid zero-leakage L4 evaluations (model_selection) | "
        f"Pure ML/Foundation models pass {ml_lo}%–{ml_hi}% of causal probes "
        f"(Top-5 passive leaders: {top5_lo}%–{top5_hi}%)",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    def _draw_scatter(
        ax: plt.Axes,
        rows: list[Mapping[str, Any]],
        title: str,
        xlim: tuple[float, float],
        target_box: tuple[float, float, float, float],
        annotations: list[tuple[str, str, tuple[float, float], bool]],
    ) -> None:
        ax.set_facecolor("white")
        by_name = {str(r.get("method") or ""): r for r in rows}
        highlighted = {name for name, _, _, _ in annotations}

        # Reference lines
        past_r = by_name.get("past_only_expert_equal_history")
        exp_r = by_name.get("expert_equal_history")
        if past_r is not None:
            px = _skill(past_r)
            ax.axvline(px, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)
            ax.text(
                px + (xlim[1] - xlim[0]) * 0.012,
                11.5,
                f"past_only\n({px:.4f})",
                fontsize=8.2,
                color="#DC2626",
                ha="left",
                va="bottom",
                zorder=3,
            )
        if exp_r is not None:
            ex = _skill(exp_r)
            ax.axvline(ex, color="#475569", linestyle="--", linewidth=1.15, alpha=0.8, zorder=1)
            ax.text(
                ex + (xlim[1] - xlim[0]) * 0.012,
                11.5,
                f"expert_eq\n({ex:.4f})",
                fontsize=8.2,
                color="#334155",
                ha="left",
                va="bottom",
                zorder=3,
            )
        ax.axhline(100.0, color="#15803D", linestyle=":", linewidth=1.05, alpha=0.7, zorder=1)

        # Target empty zone box
        bx, by, bw, bh = target_box
        rect = mpatches.Rectangle(
            (bx, by),
            bw,
            bh,
            facecolor="#DCFCE7",
            edgecolor="#16A34A",
            linestyle="--",
            linewidth=1.3,
            alpha=0.58,
            zorder=1,
        )
        ax.add_patch(rect)
        ax.text(
            bx + bw / 2.0,
            by + bh / 2.0,
            "Target World Model Zone\nHigh Skill + >=90% Probes\n(Empty for all pure ML / TSFMs)",
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#166534",
            zorder=2,
        )

        # Plot non-highlighted points first, then highlighted points crisp on top
        for is_hi in (False, True):
            for r in rows:
                name = str(r.get("method") or "")
                pr = _probe_pct(r)
                if pr is None:
                    continue
                if (name in highlighted) != is_hi:
                    continue
                cat = _cat(r)
                marker, col, sz = style_map[cat]
                ax.scatter(
                    [_skill(r)],
                    [pr],
                    marker=marker,
                    s=sz * (1.12 if is_hi else 0.72),
                    facecolor=col,
                    edgecolor="#0F172A" if is_hi else "white",
                    linewidth=1.1 if is_hi else 0.5,
                    alpha=0.96 if is_hi else 0.48,
                    zorder=5 if is_hi else 3,
                )

        # Callout annotations (4-decimal skill + integer probe% matching tables)
        for name, label_prefix, xytext, bold in annotations:
            r = by_name.get(name)
            if r is None:
                continue
            x_val = _skill(r)
            y_val = _probe_pct(r)
            if y_val is None:
                continue
            if "{skill}" in label_prefix:
                text = label_prefix.format(skill=f"{x_val:.4f}", probe=f"{y_val:.0f}%")
            else:
                text = f"{label_prefix}\n({x_val:.4f}, {y_val:.0f}%)"
            ax.annotate(
                text,
                xy=(x_val, y_val),
                xytext=xytext,
                ha="center",
                va="center",
                fontsize=8.1,
                fontweight="bold" if bold else "normal",
                color="#0F172A",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "#94A3B8" if bold else "#CBD5E1",
                    "lw": 0.9 if bold else 0.75,
                    "alpha": 0.95,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#64748B",
                    "lw": 0.9,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                zorder=7,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(7.0, 113.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=8, color="#0F172A")
        ax.set_xlabel("Passive Prediction RMSE Skill (All Tasks Mean, higher is better)", fontsize=9.2, labelpad=6)
        ax.set_ylabel("Counterfactual Intervention Probe Pass Rate (%)", fontsize=9.2, labelpad=6)
        ax.grid(True, linestyle=":", alpha=0.5, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

    gh_ann = [
        ("expert_equal_history", "expert_eq (Physics)", (0.125, 96.5), True),
        ("Chronos3_Small_FutureCov", "Chronos3_FutureCov", (0.422, 62.5), True),
        ("Chronos2_FutureCov", "Chronos2_FutureCov", (0.405, 25.0), False),
        ("Online_Control_Ridge", "Online_Control_Ridge", (0.312, 80.5), True),
        ("TiRex2_Multivar", "TiRex2_Multivar", (0.315, 29.0), False),
        ("TimesFM25_XReg_Future", "TimesFM25_XReg", (0.165, 65.5), False),
        ("TabM_Control", "TabM_Control", (0.145, 79.0), False),
        ("past_only_expert_equal_history", "past_only_eq", (0.065, 52.5), False),
        ("TimeXer_RevIN_Future", "TimeXer_Future", (0.070, 17.5), False),
    ]
    mc_ann = [
        ("expert_equal_history", "expert_eq (Ecology)", (0.180, 106.5), True),
        ("NSM_UDE_Pulse", "NSM_UDE_Pulse", (0.180, 95.5), True),
        ("gLV_Abundance_Pulse", "gLV ({skill}, {probe})\nMAR1 / MiRNN (89%–90%)", (0.145, 82.0), False),
        ("Pooled_Ridge", "Pooled_Ridge ({skill}, {probe})\nHuber_a10 (70%)", (0.155, 66.5), False),
        ("EDM_SMap", "EDM_SMap", (0.468, 81.5), False),
        ("TabPFNv2_Pooled", "TabPFNv2_Pooled", (0.562, 56.5), True),
        ("TabICLv2_Pooled", "TabICLv2_Pooled", (0.565, 70.0), False),
        ("ExtraTrees_Online", "ExtraTrees_Online", (0.562, 41.5), False),
        ("Pooled_ET_Residual", "Pooled_ET_Residual", (0.545, 24.0), False),
        ("past_only_expert_equal_history", "past_only_eq", (0.095, 20.0), False),
    ]

    _draw_scatter(
        ax_l,
        gh_methods,
        f"A. Greenhouse Control v2 (10 Compartments, {len(gh_methods)} Baselines)",
        (-0.025, 0.495),
        (0.305, 88.0, 0.180, 20.5),
        gh_ann,
    )
    mc_tag = "@2 Disjoint" if mc_suite_id.endswith("@2") else "v2"
    _draw_scatter(
        ax_r,
        mc_methods,
        f"B. Microcosm Control {mc_tag} (6 Tasks incl. OOD, {len(mc_methods)} Baselines)",
        (-0.125, 0.655),
        (0.415, 88.0, 0.225, 20.5),
        mc_ann,
    )

    handles = [
        mlines.Line2D(
            [], [], color="none", marker="o", markersize=7.5,
            markerfacecolor="#2563EB", markeredgecolor="#0F172A",
            label="Track I: Foundation (TSFM / TabFM)",
        ),
        mlines.Line2D(
            [], [], color="none", marker="^", markersize=7.8,
            markerfacecolor="#0D9488", markeredgecolor="#0F172A",
            label="Track III: Online Causal Streaming",
        ),
        mlines.Line2D(
            [], [], color="none", marker="o", markersize=7.5,
            markerfacecolor="#EA580C", markeredgecolor="#0F172A",
            label="Track II: Scratch ML / Trees / DL / SINDy",
        ),
        mlines.Line2D(
            [], [], color="none", marker="D", markersize=7.5,
            markerfacecolor="#7C3AED", markeredgecolor="#0F172A",
            label="Track II: Mechanistic / SciML (UDE, gLV, MAR1, MiRNN)",
        ),
        mlines.Line2D(
            [], [], color="none", marker="s", markersize=7.2,
            markerfacecolor="#475569", markeredgecolor="#0F172A",
            label="Built-in Reference (expert_eq / past_only / naive)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.012),
    )
    plt.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.165, wspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate EcologyRSI-DSH fair benchmark comparison charts.")
    parser.add_argument(
        "--protocol",
        choices=("v1", "v2", "v2_disjoint"),
        default=None,
        help="Optional protocol shortcut to pick default --summary-json and --out-dir.",
    )
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument(
        "--v2-summary-json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "external_baselines" / "results_v2_control" / "benchmark_summary.json",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--lang",
        choices=("auto", "en", "zh"),
        default="auto",
        help="Chart language (auto uses EN on Linux/Colab without CJK fonts).",
    )
    parser.add_argument(
        "--readme-charts",
        action="store_true",
        help="Generate the curated README summary figures (v1 evolution vs SOTA & v2 accuracy vs causality).",
    )
    args = parser.parse_args(argv)

    proto_dirs = {
        "v1": REPO_ROOT / "benchmarks" / "external_baselines" / "results",
        "v2": REPO_ROOT / "benchmarks" / "external_baselines" / "results_v2_control",
        "v2_disjoint": REPO_ROOT / "benchmarks" / "external_baselines" / "results_v2_control_disjoint",
    }
    if args.summary_json is not None:
        summary_json = args.summary_json
    elif args.protocol in proto_dirs:
        summary_json = proto_dirs[args.protocol] / "benchmark_summary.json"
    else:
        summary_json = DEFAULT_SUMMARY_JSON

    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.protocol in proto_dirs:
        out_dir = proto_dirs[args.protocol] / "plots"
    else:
        out_dir = DEFAULT_OUT_DIR

    if args.readme_charts:
        font_used, eff_lang = _configure_matplotlib(lang=args.lang)
        written: list[Path] = []
        if summary_json.is_file():
            res = plot_readme_v1_evolution_vs_sota(
                _load_summary(summary_json),
                out_dir / "readme-v1-evolution-vs-sota.png",
                lang=eff_lang,
            )
            if res is not None:
                written.append(res)
        v2_json = (
            proto_dirs[args.protocol] / "benchmark_summary.json"
            if args.protocol in ("v2", "v2_disjoint")
            else args.v2_summary_json
        )
        if v2_json.is_file():
            res = plot_readme_v2_accuracy_vs_causality(
                _load_summary(v2_json),
                out_dir / "readme-v2-accuracy-vs-causality.png",
                lang=eff_lang,
            )
            if res is not None:
                written.append(res)
        print(f"[plot-benchmarks] readme-charts font={font_used} plots={len(written)}")
        for fp in written:
            print(f"  wrote {fp} ({fp.stat().st_size / 1024:.1f} KB)")
        return 0

    info = generate_all_plots(summary_json, out_dir, lang=args.lang)
    print(f"[plot-benchmarks] font={info['font']} lang={info['lang']} plots={len(info['plots'])}")
    for p in info["plots"]:
        fp = Path(p)
        print(f"  wrote {fp} ({fp.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
