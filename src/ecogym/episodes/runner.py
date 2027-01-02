"""Run one episode: a DSH agent solves a task in a sandbox, the judge scores its last submission.

Steps: build the workspace (task contract, visible data, expert guidance, the
harness), judge the starting program on the local check, run one agent
session (``ecogym.episodes.agent``) with the ecogym tools, judge the scored
program on the hidden scored stage (the latest accepted submission that beats
the starting program locally by ``REPLACE_MARGIN``, else the starting program;
see ``ecogym.episodes.tools``), store its forecasts next to the trajectory,
and log every step to the ledger.
Nothing the agent writes is trusted: submissions are snapshotted without
following links, and only the judge's numbers are recorded as scores.

The time budget counts awake time (``ecogym.kernel.clock``): a machine that
sleeps pauses the episode instead of spending its minutes.

Agents tend to declare the task done long before their time is up. An agent
that ends with more than ``CONTINUE_SHARE`` of its time left gets a follow-up session
in the same workspace (at most three), told how much time is left, what its
current submission is and what it last replied; every harness version is
treated the same, so this does not bias comparisons.

An episode whose agent never got a model reply is ``infra_failed``: a
failure of the service, not of the harness, which callers may retry. So is
one whose agent could not work for more than ``STALL_SHARE`` of its time
because model calls failed (``Session.stalled_seconds``: the waits on failed
calls, and the rest of the time when the session ended while its calls kept
failing): it is scored and kept, but its score measures the provider's
trouble more than the harness (in evo:7fa21a9920cd an incumbent episode lost
381 of its 480 seconds that way, never submitted and scored as its crashing
template). An episode stopped
during its session or its judging (``cancel``) is recorded as
``interrupted``, unscored, before the interruption propagates. One whose
agent never reached the gateway (``ecogym.episodes.agent.AgentCrashed``)
failed on this machine, not at the provider: it is recorded as ``error``,
unscored, and the error propagates, as any other error does, carrying the
episode's id (``episode``).
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from ..evaluation.harness import Bench
from ..harness import EFFORTS, resolve
from ..harness.modules import (
    RUNTIME_MODULES_PACKAGE,
    load_modules_isolated_from_dir,
    scan_predictor_module_usage,
)
from ..kernel import clock
from ..kernel.canonical import digest
from ..kernel.ledger import Ledger
from ..task.spec import task_spec
from . import expert
from .agent import (
    SESSION_TELEMETRY_KEYS,
    AgentSpec,
    Cancelled,
    Session,
    _read_stderr_tail,
    make_gateway,
    run_agent,
    session_telemetry_dict,
)
from .gateway import SLOW_WAIT_COMPENSATION_WEIGHT, STALL_COMPENSATION_SHARE, GatewayTimeouts
from .judge import (
    Limits,
    file_digest,
    judge_protocol_for,
    judge_steady,
    missing,
    reference_scores,
    report_of,
    save_predictions,
)
from .mcp import ToolError
from .outcome import (
    _INFRA_INVALID_STATUSES,
    PROVIDER_STARVED_COMBINED_LOSS_SHARE,
    classify_episode_outcome,
    combined_provider_loss,
    is_provider_starved,
)
from .sandbox import discover_runtime, ecogym_home, scratch_root
from .tools import (
    DEFAULT_LOCAL_SELECTION,
    EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE,
    EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS,
    LADDER_FREE_EVALS,
    LOCAL_PROBE_MAX_SECONDS,
    LOCAL_PROBE_MAX_TOTAL_SECONDS,
    MODE_B_RATCHET_UPGRADE_GRACE_SECONDS,
    NON_TRIVIAL_START_SCORE,
    REPLACE_MARGIN,
    EpisodeTools,
    StartCache,
    keep_start_zero_eval_floor,
    selection_rule_text,
    snapshot,
    starting_program,
)
from .workspace import LOCAL_STAGE, SCORED_STAGE, export_visible, provision_start_backup, task_brief

EVENT_KINDS = frozenset({"episode_started", "episode_evaluated", "episode_submitted", "episode_note",
                         "expert_question", "episode_scored", "episode_finished"})
PROMPT = ("请先阅读当前目录下的 TASK.md、AGENTS.md 和 data/profile.md（若 AGENTS.md 与 TASK.md 或工具返回规则不一致，"
          "一律以 TASK.md 和工具返回为准；起始模板的完整本地检验明细已预置在 data/start_eval.json 中，"
          "切勿在未改代码前空跑 evaluate_local），并按需通过 skill 工具查阅工作区挂载的 skills/ 技能库，"
          "然后独立完成任务：在拟合期内部切分多窗口验证思路，"
          "临时脚本与备份放在 ./notes/ 下（严禁写 /tmp/）；每次 ecogym 工具返回都带真实剩余分钟数 minutes_left，"
          "切勿凭步数或感觉估算时间（快模型剩 ≥4 分钟勿提前收尾；慢模型剩 ≤25% 及时收尾记 note 与写报告）；"
          "修改 submission/ 后用 evaluate_local 检验（初始免费额度内无额外 Ladder 抬升），"
          "通过替换门槛时立即调用 submit 锁定里程碑；若充分验证后决定保留有效起始模板，可调用 keep_start(reason)。")
PREDICTIONS = "scored.npz"
CONTINUE_SHARE = 0.35  # an agent that ends with more than this share of its time left gets a follow-up session
CONTINUE_MIN_SECONDS_WITH_SUB = 240.0  # avoid launching a rushed continuation (<4 min) once a passing sub is locked
CONTINUE_PROVIDER_STALL_SHARE = 0.25  # stop follow-ups once a passing sub is locked and provider is stalling/failing
MAX_CONTINUATIONS = 3
DIMINISHING_RETURN_GAIN = 0.005  # scalar fallback when paired block SE is unavailable
DIMINISHING_RETURN_SE_MULT = 0.50  # stop follow-ups when marginal gain falls inside c * SE_uq_paired noise band
DIMINISHING_RETURN_SE_FLOOR = 0.001  # minimum noise-band floor on very high-SNR tasks
STRONG_START_EARLY_EXIT_SCORE = 0.15  # strong starting template threshold for post-submission early exit
STALL_SHARE = 0.5  # an episode whose agent waited on failed model calls for more of its time is infra_failed
ZERO_PROGRESS_STALL_SHARE = 0.15  # timeout/non-zero exit with zero evals/subs after stalls is infra_failed
NO_SUBMISSION_TIMEOUT_STALL_SHARE = 0.25  # timeout with 0 passing subs after >=25% uncompensated & >=45% total lost
NO_SUBMISSION_TIMEOUT_LOST_SHARE = 0.45
NO_SUBMISSION_HARD_STALL_SHARE = 0.35  # any status w/ 0 passing subs & >35% uncompensated hard stall is infra_failed
NO_SUBMISSION_OUTAGE_FAILED_CALLS = 6  # any status w/ 0 passing subs, >=6 failed calls & >50% lost is infra_failed
NO_SUBMISSION_OUTAGE_LOST_SHARE = 0.50
CRASHED_TRANSPORT_FAILED_CALLS = 3  # crashed session w/ >=3 failed calls & transport/SSL/5xx error is infra_failed
SLOW_STARVE_BUDGET_SHARE = 0.25  # legacy excess LLM wait share reference
SLOW_STARVE_MIN_CALLS = 3  # minimum slow LLM HTTP calls before marking provider_starved
SLOW_STARVE_LOW_PROGRESS_SECONDS = 300.0  # legacy low-progress wait reference
SLOW_STARVE_LOW_PROGRESS_MIN_CALLS = 4  # minimum slow LLM HTTP calls for low-progress threshold
SLOW_STARVE_STALL_SHARE = 0.20  # (ttfb_excess + stream_pause) share of budget marking timeout as provider_starved
SLOW_STARVE_STALL_LOW_PROGRESS_SECONDS = 240.0  # absolute (ttfb_excess + stream_pause) threshold on low progress
SLOW_STARVE_MIN_THROUGHPUT_TOK_PER_SEC = 12.0  # fallback degraded throughput threshold (< 12 tok/s when uncalibrated)
SLOW_STARVE_UNCOMP_EXCESS_SHARE = 0.30  # uncompensated stall + throttle delay share of budget for starvation
SLOW_STARVE_MIN_THROUGHPUT_CALLS = 3  # minimum answered/slow calls before throughput starvation triggers
SLOW_STARVE_MIN_STREAM_WAIT_SECONDS = 180.0  # minimum active streaming wait before judging throughput starvation
COMBINED_PROVIDER_LOSS_SHARE = PROVIDER_STARVED_COMBINED_LOSS_SHARE  # SSoT alias from episodes.outcome
EARLY_SSE_DEGENERATE_BUDGET_SHARE = 0.50  # early termination share for zero-progress provider SSE repetition abort
WEAK_START_THRESHOLD = 0.05  # starting template local score below this is treated as a naive/weak baseline
STRONG_START_KEEP_SCORE = 0.08  # starting template threshold for zero-eval stuck guard
STRONG_START_KEEP_ELAPSED_SHARE = 0.45  # fallback work threshold if agent did not log a note or local eval
STRONG_START_STUCK_ELAPSED_SHARE = 0.60  # stop forcing continuations if strong-start agent spent >=60% with 0 evals


def _deliberate_strong_template_keep(
    tools: EpisodeTools,
    reply: str,
    *,
    left: float,
    minutes: float,
    max_ref_local: float | None = None,
) -> bool:
    """Whether the agent explicitly called ``keep_start(reason)`` after real investigation.

    Uses structured ``tools.kept_start`` state instead of brittle prose regex matching, while blocking
    naive/negative starts (<= ``NON_TRIVIAL_START_SCORE``), requiring ``has_eval`` on weak/mid-tier
    starts below the reference-aware strong floor, and guarding against lazy early quits.
    """

    del reply
    start = getattr(tools, "start", None)
    if not isinstance(start, dict) or not start.get("healthy"):
        return False
    kept = getattr(tools, "kept_start", None)
    if not kept:
        return False
    if isinstance(kept, dict) and not str(kept.get("reason") or "").strip():
        return False
    score = (start.get("local") or {}).get("score")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score)):
        return False
    start_score = float(score)
    if start_score <= NON_TRIVIAL_START_SCORE:
        return False
    has_eval = int(getattr(tools, "evaluations", 0) or 0) > 0
    has_notes = len(getattr(tools, "notes", ()) or ()) > 0
    elapsed = max(0.0, float(minutes) * 60.0 - float(left))
    spent_meaningful_time = minutes > 0 and elapsed >= STRONG_START_KEEP_ELAPSED_SHARE * float(minutes) * 60.0
    eff_ref = _resolve_max_ref_local(tools, max_ref_local)
    keep_floor = _keep_start_strong_floor(eff_ref)
    if start_score < keep_floor - 1e-12:
        return bool(has_eval and spent_meaningful_time)
    return bool(has_eval or has_notes or spent_meaningful_time)


def _resolve_max_ref_local(tools: Any, max_ref_local: float | None) -> float | None:
    if (
        max_ref_local is not None
        and isinstance(max_ref_local, (int, float))
        and not isinstance(max_ref_local, bool)
        and math.isfinite(float(max_ref_local))
    ):
        return float(max_ref_local)
    raw_override = getattr(tools, "_max_ref_local_override", None)
    if (
        raw_override is not None
        and isinstance(raw_override, (int, float))
        and not isinstance(raw_override, bool)
        and math.isfinite(float(raw_override))
    ):
        return float(raw_override)
    return None


def _max_local_reference_score(bench: Bench) -> float | None:
    """Maximum finite built-in reference score on the visible local stage (zero hidden leakage)."""

    try:
        refs = reference_scores(bench, LOCAL_STAGE)
    except Exception:
        return None
    if not isinstance(refs, dict):
        return None
    vals = [
        float(v)
        for v in refs.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    return max(vals) if vals else None


def _weak_start_floor(max_ref_local: float | None = None) -> float:
    if (
        max_ref_local is not None
        and isinstance(max_ref_local, (int, float))
        and not isinstance(max_ref_local, bool)
        and math.isfinite(float(max_ref_local))
    ):
        return max(WEAK_START_THRESHOLD, float(max_ref_local))
    return WEAK_START_THRESHOLD


def _keep_start_strong_floor(max_ref_local: float | None = None) -> float:
    return keep_start_zero_eval_floor(max_ref_local)


def _strong_start_early_exit_floor(max_ref_local: float | None = None) -> float:
    if (
        max_ref_local is not None
        and isinstance(max_ref_local, (int, float))
        and not isinstance(max_ref_local, bool)
        and math.isfinite(float(max_ref_local))
    ):
        return max(STRONG_START_EARLY_EXIT_SCORE, float(max_ref_local))
    return STRONG_START_EARLY_EXIT_SCORE


def _episode_prompt(
    start: dict[str, Any] | None,
    *,
    model_context: Any | None = None,
    free_evals: int | None = None,
    max_ref_local: float | None = None,
) -> str:
    """Initial prompt; dynamically matches Ladder free-evals count and adds Mode B guidance when enabled."""

    weak_floor = _weak_start_floor(max_ref_local)
    raw_start_score = (start.get("local") or {}).get("score") if isinstance(start, dict) else None
    start_score = (
        float(raw_start_score)
        if isinstance(raw_start_score, (int, float))
        and not isinstance(raw_start_score, bool)
        and math.isfinite(float(raw_start_score))
        else None
    )
    weak_start = start is None or not start.get("healthy") or start_score is None or start_score < weak_floor
    eff_free = int(free_evals) if (free_evals is not None and int(free_evals) > 0) else LADDER_FREE_EVALS
    text = PROMPT.replace(
        "初始免费额度内无额外 Ladder 抬升",
        f"前 {eff_free} 次不同代码检验无额外 Ladder 抬升",
    )
    if weak_start:
        rel_clause = (
            f"（本地分 {start_score:+.4f} 低于本任务参考门槛 {weak_floor:+.4f}）"
            if (
                start is not None
                and start.get("healthy")
                and start_score is not None
                and weak_floor > WEAK_START_THRESHOLD
            )
            else ""
        )
        text += (
            f" 当前起始模板为朴素/弱基线{rel_clause}，请勿把大量时间花在重复探索或自建慢速全量回测上："
            "在前 1/3 时间内先实现第一版干净有效模型并直接用 evaluate_local"
            "（walk_forward/1 已含更早拟合折前滚校验）确认，"
            "通过后立刻 submit 锁定保底里程碑，再基于该里程碑逐步迭代。"
        )
    else:
        text += (
            " 起始模板只读备份位于 `notes/start_backup/`；若 2 次局部增量改动仍未过替换门槛，"
            "可直接尝试干净重写专用脚本对比（无通过提交时裁判自动回退起始模板保底）。"
        )
    text += " 严禁使用 `sleep` 循环轮询后台进程，实验脚本请在前台同步运行。"
    if model_context is not None and getattr(model_context, "enabled", False):
        cfg = getattr(model_context, "config", None)
        acquire_on = bool(getattr(cfg, "model_acquire_enabled", True))
        pretrained_on = bool(getattr(cfg, "model_pretrained_enabled", False))
        training_on = bool(getattr(cfg, "model_training_enabled", True))
        dev = str(getattr(cfg, "model_device", "auto") or "auto")
        hw_desc = f"设备 {dev}"
        ready_preview: list[str] = []
        try:
            from .models.catalog import ALL_MODEL_TOOLS, MODEL_CATALOG, probe_capabilities

            caps = probe_capabilities(dev)
            hw = caps.get("hardware") or {}
            if hw.get("label"):
                hw_desc = str(hw["label"])
            models_meta = caps.get("models") or {}
            runtime_ready = bool(caps.get("model_runtime_ready", False))
            for mid in getattr(model_context, "allowed_models", ()) or ():
                if not pretrained_on and mid in MODEL_CATALOG:
                    continue
                spec = ALL_MODEL_TOOLS.get(mid)
                if spec is None or not spec.supported:
                    continue
                st = str((models_meta.get(mid) or {}).get("status") or "")
                if st in ("gated", "unsupported", "cuda_only") or (runtime_ready and st == "missing_dep"):
                    continue
                ready_preview.append(mid)
        except Exception:
            ready_preview = list(getattr(model_context, "allowed_models", ()) or ())[:8]
        preview_str = "、".join(ready_preview[:8]) + (" 等" if len(ready_preview) > 8 else "")
        if pretrained_on:
            text += (
                f" 【已启用 Mode B 模型工具 `ecogym_models`（宿主硬件：{hw_desc}）】"
                f"宿主 ML/GPU Worker 已就绪（可用：{preview_str or '见 ecogym_models.list_available()'}），"
                "可直接 `import ecogym_models` 调用预训练时序基座/表格 ICL/GBDT/深度模型（详见 TASK.md 底部）；"
                "建议尽早试跑强基座并与特征工程、残差校准或在线适应结合验证，不要只局限于纯 sklearn/numpy。"
                "【重要·TSFM 批量预热契约】`forecast_tsfm(..., use_raw_history=True)` "
                "第 1 步会在 GPU 上一次性预热整个阶段"
                "（耗时约 10–200 秒，宿主自动延长看门狗且不计入 `forecast_seconds`），第 2..N 步命中缓存 `<1ms`；"
                "严禁编写包含第 1 步在内的平均/单步耗时熔断开关（如 `avg_seconds > 2.5`），"
                "回退仅使用 `try/except Exception` 或仅统计第 2 步及以后（`calls >= 2`）。"
                "在 `fit()` 中对多起点做因果折外（OOF）推理/校准时，务必调用单次批量 "
                "`ecogym_models.forecast_tsfm_batch(model_id, history, spec, origins, "
                "future=..., mask_future_roles=...)`"
                "（复用每起点缓存），严禁在 `fit()` 中用循环串行调用 `forecast_tsfm`。"
            )
        elif training_on:
            trainer_clause = f"可用内置训练器：{preview_str}；" if preview_str else ""
            acquire_clause = (
                "若外循环智能体已按需动态安装开源框架或下载本地权重，还可通过 "
                "`ecogym_models.list_acquired_models()` / `acquired_model_path(repo_id)` "
                "在无网 GPU 沙箱内离线加载并封装、微调或集成；"
                if acquire_on
                else ""
            )
            text += (
                f" 【已启用 Mode B 自主建模与自训工具 `ecogym_models`（宿主硬件：{hw_desc}；零预下载基座权重）】"
                f"宿主无网隔离 `model-python` 算子底座（PyTorch/torchdiffeq/GBDT/ONNX/SafeTensors）已就绪"
                f"（{trainer_clause}详见 TASK.md 底部），**未预下载任何外部预训练模型**；"
                "可直接 `import ecogym_models` 复用自训模型制品（`predict_artifact` / `load_artifact_tensors`），"
                f"{acquire_clause}"
                "或在 `Predictor.fit(history, future=...)` 中用 `fit_custom_model` / `predict_custom_model`"
                "（或带 `future` 的 `fit_sequence` / `fit_tabular`）从零因果现训自研架构并与轻量模型融合验证。"
            )
    return text


def _normalize_model_device(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt.startswith("cuda") or txt == "gpu":
        return "cuda"
    if txt.startswith("mps"):
        return "mps"
    if txt == "cpu":
        return "cpu"
    return ""


def _collect_episode_model_devices(
    *,
    report: Mapping[str, Any] | None = None,
    tools: Any | None = None,
) -> tuple[str | None, list[str]]:
    devs: set[str] = set()

    def _add_from_mapping(obj: Mapping[str, Any] | None) -> None:
        if not isinstance(obj, Mapping):
            return
        raw_list = obj.get("model_tool_devices_used")
        if isinstance(raw_list, (list, tuple, set)):
            for item in raw_list:
                norm = _normalize_model_device(item)
                if norm:
                    devs.add(norm)
        raw_single = obj.get("model_tool_device_used")
        norm_single = _normalize_model_device(raw_single)
        if norm_single:
            devs.add(norm_single)

    _add_from_mapping(report)
    if tools is not None:
        devs_fn = getattr(tools, "model_tool_devices_used", None)
        if callable(devs_fn):
            for item in devs_fn() or ():
                norm = _normalize_model_device(item)
                if norm:
                    devs.add(norm)
        else:
            dev_fn = getattr(tools, "model_tool_device_used", None)
            if callable(dev_fn):
                norm = _normalize_model_device(dev_fn())
                if norm:
                    devs.add(norm)
    sorted_devs = sorted(devs)
    if not sorted_devs:
        return None, []
    if "cuda" in sorted_devs:
        return "cuda", sorted_devs
    if "mps" in sorted_devs:
        return "mps", sorted_devs
    return sorted_devs[0], sorted_devs


def _extract_model_tool_seconds(source: Any, *, key: str = "model_tool_seconds") -> float:
    """Extract non-negative finite ``model_tool_seconds`` from a judge report or ``EpisodeTools`` instance."""

    raw: Any = None
    if isinstance(source, Mapping):
        raw = source.get(key)
    elif source is not None:
        raw = getattr(source, key, None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return round(val, 3)
    return 0.0


def _episode_model_tool_telemetry(
    *,
    tools: Any | None = None,
    report: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Unified local + scored model-tool latency & bounded GPU extension accounting on every ``episode_finished``."""

    local_s = _extract_model_tool_seconds(tools)
    scored_s = _extract_model_tool_seconds(report)
    local_ww = _extract_model_tool_seconds(tools, key="warmup_wait_seconds")
    scored_ww = _extract_model_tool_seconds(report, key="warmup_wait_seconds")
    total_ww = round(local_ww + scored_ww, 3)
    out: dict[str, float] = {
        "model_tool_seconds": round(local_s + scored_s, 3),
        "local_model_tool_seconds": local_s,
        "scored_model_tool_seconds": scored_s,
        **({"warmup_wait_seconds": total_ww} if total_ww > 0.0 else {}),
    }
    gpu_telem_fn = getattr(tools, "gpu_tool_telemetry", None) if tools is not None else None
    if callable(gpu_telem_fn):
        with contextlib.suppress(Exception):
            raw_gpu = gpu_telem_fn()
            if isinstance(raw_gpu, Mapping):
                for gkey in (
                    "gpu_tool_seconds",
                    "gpu_tool_extended_seconds",
                    "warmup_wait_extended_seconds",
                    "gpu_tool_extension_cap_seconds",
                ):
                    gval = raw_gpu.get(gkey)
                    if (
                        isinstance(gval, (int, float))
                        and not isinstance(gval, bool)
                        and math.isfinite(float(gval))
                        and float(gval) > 0.0
                    ):
                        out[gkey] = round(float(gval), 3)
    elif tools is not None:
        for gkey in ("gpu_tool_seconds", "gpu_tool_extended_seconds", "warmup_wait_extended_seconds"):
            gval = _extract_model_tool_seconds(tools, key=gkey)
            if gval > 0.0:
                out[gkey] = gval
    return out


def _resolve_output_tokens(
    session: Any,
    gateway: Any | None = None,
    gw_dict: Mapping[str, Any] | None = None,
) -> int | None:
    """Resolve completion/output token count from gateway or session activity telemetry if recorded."""

    if isinstance(gw_dict, Mapping):
        val = gw_dict.get("output_tokens")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and int(val) > 0:
            return int(val)
    for src in (gateway, session):
        if src is None:
            continue
        for attr in ("output_tokens", "completion_tokens"):
            val = getattr(src, attr, None)
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                and int(val) > 0
            ):
                return int(val)
    activity = getattr(session, "activity", None)
    if isinstance(activity, Mapping):
        usage = activity.get("usage")
        if isinstance(usage, Mapping):
            total_out = 0
            found = False
            for k in ("output_tokens", "completion_tokens"):
                v = usage.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and int(v) > 0:
                    total_out += int(v)
                    found = True
            if found:
                return total_out
            for sub in usage.values():
                if isinstance(sub, Mapping):
                    for k in ("output_tokens", "completion_tokens"):
                        v = sub.get(k)
                        if (
                            isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            and math.isfinite(float(v))
                            and int(v) > 0
                        ):
                            total_out += int(v)
                            found = True
                            break
            if found:
                return total_out
    return None


def _gateway_telemetry(session: Any, gateway: Any | None = None) -> dict[str, Any]:
    """Extract LLM HTTP slow-wait, stall/pause, output-token throughput, and gateway hint counters."""

    gw_dict: dict[str, Any] = {}
    if gateway is not None:
        to_dict_fn = getattr(gateway, "to_dict", None)
        if callable(to_dict_fn):
            with contextlib.suppress(Exception):
                raw = to_dict_fn()
                if isinstance(raw, dict):
                    gw_dict = raw

    def _int_metric(key: str) -> int:
        val = gw_dict.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return max(0, int(val))
        for src in (gateway, session):
            if src is None:
                continue
            attr = getattr(src, key, None)
            if isinstance(attr, (int, float)) and not isinstance(attr, bool) and math.isfinite(float(attr)):
                return max(0, int(attr))
        return 0

    def _float_metric(key: str) -> float:
        val = gw_dict.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return round(max(0.0, float(val)), 1)
        for src in (gateway, session):
            if src is None:
                continue
            attr = getattr(src, key, None)
            if isinstance(attr, (int, float)) and not isinstance(attr, bool) and math.isfinite(float(attr)):
                return round(max(0.0, float(attr)), 1)
        return 0.0

    llm_wait = _float_metric("llm_wait_seconds")
    active_stream_measured = _float_metric("active_stream_seconds")
    qualifying_out_tokens = _int_metric("qualifying_output_tokens")
    ttfb_excess = _float_metric("ttfb_excess_seconds")
    stream_pause = _float_metric("stream_pause_seconds")
    excess_slow = _float_metric("excess_slow_wait_seconds")
    slow_comp = _float_metric("slow_wait_compensated_seconds")
    throttle_excess = _float_metric("throttle_excess_seconds")
    throttle_comp = _float_metric("throttle_compensated_seconds")
    uncomp_excess_slow = round(max(0.0, excess_slow - slow_comp - throttle_comp), 1)
    out_tokens = _resolve_output_tokens(session, gateway, gw_dict)
    if active_stream_measured >= 1.0 and qualifying_out_tokens > 0:
        tok_per_sec = round(float(qualifying_out_tokens) / active_stream_measured, 2)
    else:
        active_stream_s = max(0.0, llm_wait - (ttfb_excess + stream_pause))
        tok_per_sec = (
            round(float(out_tokens) / active_stream_s, 2)
            if (out_tokens is not None and active_stream_s >= 1.0)
            else None
        )
    raw_ref_tps = gw_dict.get("baseline_stream_tps")
    if raw_ref_tps is None:
        for src in (gateway, session):
            if src is None:
                continue
            cand = getattr(src, "baseline_stream_tps", None)
            if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
                raw_ref_tps = float(cand)
                break
    baseline_stream_tps = (
        round(float(raw_ref_tps), 2)
        if isinstance(raw_ref_tps, (int, float))
        and not isinstance(raw_ref_tps, bool)
        and math.isfinite(float(raw_ref_tps))
        and float(raw_ref_tps) > 0.0
        else None
    )
    raw_recent_tps = gw_dict.get("recent_stream_tps")
    if raw_recent_tps is None:
        for src in (gateway, session):
            if src is None:
                continue
            cand = getattr(src, "recent_stream_tps", None)
            if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
                raw_recent_tps = float(cand)
                break
    recent_stream_tps = (
        round(float(raw_recent_tps), 2)
        if isinstance(raw_recent_tps, (int, float))
        and not isinstance(raw_recent_tps, bool)
        and math.isfinite(float(raw_recent_tps))
        and float(raw_recent_tps) > 0.0
        else None
    )
    raw_tps_tier = gw_dict.get("throughput_concurrency_tier")
    if not (isinstance(raw_tps_tier, str) and raw_tps_tier.strip()):
        for src in (gateway, session):
            if src is None:
                continue
            cand_tier = getattr(src, "throughput_concurrency_tier", None)
            if isinstance(cand_tier, str) and cand_tier.strip():
                raw_tps_tier = cand_tier
                break
    throughput_concurrency_tier = (
        raw_tps_tier.strip().lower()
        if isinstance(raw_tps_tier, str) and raw_tps_tier.strip()
        else None
    )
    local_queue_timeouts = _int_metric("local_queue_timeouts")
    local_queue_timeout_seconds = _float_metric("local_queue_timeout_seconds")
    if local_queue_timeout_seconds <= 0.0 and gateway is not None:
        lqt_fn = getattr(gateway, "local_queue_timeout_seconds", None)
        if callable(lqt_fn):
            with contextlib.suppress(Exception):
                raw_lqt = float(lqt_fn())
                if math.isfinite(raw_lqt) and raw_lqt > 0.0:
                    local_queue_timeout_seconds = round(raw_lqt, 1)
    raw_sat = gw_dict.get("throttle_cap_saturated")
    if raw_sat is None:
        sat_fn = getattr(gateway, "throttle_cap_saturated", None) if gateway is not None else None
        if callable(sat_fn):
            with contextlib.suppress(Exception):
                raw_sat = bool(sat_fn(include_ongoing=False))
        elif session is not None:
            raw_sat = bool(getattr(session, "throttle_cap_saturated", False))
    throttle_cap_saturated = bool(raw_sat)

    raw_last_sse = gw_dict.get("last_chat_was_sse_degenerate")
    if raw_last_sse is None:
        for src in (gateway, session):
            if src is None:
                continue
            cand_flag = getattr(src, "last_chat_was_sse_degenerate", None)
            if isinstance(cand_flag, bool):
                raw_last_sse = cand_flag
                break
    last_chat_was_sse_degenerate = bool(raw_last_sse)

    return {
        "budget_hints_emitted": _int_metric("budget_hints_emitted"),
        "zero_eval_checkpoints_emitted": _int_metric("zero_eval_checkpoints_emitted"),
        "token_budget_hints_emitted": _int_metric("token_budget_hints_emitted"),
        "pacing_hints_emitted": _int_metric("pacing_hints_emitted"),
        "noop_hints_emitted": _int_metric("noop_hints_emitted"),
        "noop_hard_errors_emitted": _int_metric("noop_hard_errors_emitted"),
        "sse_degenerate_aborts": _int_metric("sse_degenerate_aborts"),
        "main_sse_degenerate_aborts": _int_metric("main_sse_degenerate_aborts"),
        "sse_degenerate_retries": _int_metric("sse_degenerate_retries"),
        "sse_degenerate_graceful_stops": _int_metric("sse_degenerate_graceful_stops"),
        "last_chat_was_sse_degenerate": last_chat_was_sse_degenerate,
        "slow_call_count": _int_metric("slow_call_count"),
        "excess_slow_wait_seconds": excess_slow,
        "uncompensated_excess_slow_wait_seconds": uncomp_excess_slow,
        "llm_wait_seconds": llm_wait,
        "active_stream_seconds": active_stream_measured,
        "qualifying_output_tokens": qualifying_out_tokens,
        "hard_stall_compensated_seconds": _float_metric("hard_stall_compensated_seconds"),
        "slow_wait_compensated_seconds": slow_comp,
        "ttfb_excess_seconds": ttfb_excess,
        "stream_pause_seconds": stream_pause,
        "throttle_excess_seconds": throttle_excess,
        "throttle_compensated_seconds": throttle_comp,
        "throttle_cap_saturated": throttle_cap_saturated,
        "local_queue_timeouts": local_queue_timeouts,
        "local_queue_timeout_seconds": local_queue_timeout_seconds,
        **({"baseline_stream_tps": baseline_stream_tps} if baseline_stream_tps is not None else {}),
        **({"recent_stream_tps": recent_stream_tps} if recent_stream_tps is not None else {}),
        **(
            {"throughput_concurrency_tier": throughput_concurrency_tier}
            if throughput_concurrency_tier is not None
            else {}
        ),
        **({"output_tokens": int(out_tokens)} if out_tokens is not None else {}),
        **({"streaming_tokens_per_sec": tok_per_sec} if tok_per_sec is not None else {}),
    }


_TRANSPORT_ERROR_MARKERS = (
    "ssl",
    "ssleoferror",
    "timeouterror",
    "timed out",
    "connectionreseterror",
    "connectionabortederror",
    "connectionrefusederror",
    "brokenpipeerror",
    "remotedisconnected",
    "badstatusline",
    "incompleteread",
    "upstream stream idle timeout",
    "eof occurred",
    "handshake",
    "gaierror",
    "upstream failed",
    "servicedown",
)


def _is_transport_or_upstream_error(error: str) -> bool:
    """True when ``upstream_error`` indicates a transport, SSL/TLS, timeout, or 5xx upstream failure."""

    raw = str(error or "").strip().lower()
    if not raw:
        return False
    if raw.startswith(("no response:", "500:", "502:", "503:", "504:", "520:", "522:", "524:")):
        return True
    return any(marker in raw for marker in _TRANSPORT_ERROR_MARKERS)


def _resolved_hard_stall_compensated(
    session: Any,
    *,
    gateway: Any | None = None,
    extended: float = 0.0,
) -> float:
    """Resolve hard-stall compensation strictly isolated from HTTP-200 slow-wait compensation,
    with clean backward compatibility for legacy V26/pre-V26 telemetry."""

    def _opt_float(obj: Any, attr: str) -> float | None:
        if obj is None:
            return None
        val = getattr(obj, attr, None)
        if callable(val):
            with contextlib.suppress(Exception):
                val = val(include_ongoing=False)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return max(0.0, float(val))
        return None

    hard_val = _opt_float(gateway, "hard_stall_compensated_seconds")
    slow_val = _opt_float(gateway, "slow_wait_compensated_seconds")
    throttle_val = _opt_float(gateway, "throttle_compensated_seconds")
    if hard_val is None:
        hard_val = _opt_float(session, "hard_stall_compensated_seconds")
    if slow_val is None:
        slow_val = _opt_float(session, "slow_wait_compensated_seconds")
    if throttle_val is None:
        throttle_val = _opt_float(session, "throttle_compensated_seconds")
    if (
        (hard_val is not None and hard_val > 0.0)
        or (slow_val is not None and slow_val > 0.0)
        or (throttle_val is not None and throttle_val > 0.0)
    ):
        return min(extended, hard_val or 0.0) if extended > 0.0 else (hard_val or 0.0)
    # Legacy telemetry where split fields are absent or both 0.0 while extended > 0.0:
    # if excess_slow_wait_seconds > 0 (V26 mixed ledger), strip its estimated 0.75 share so HTTP-200
    # slow-wait extension can never mask real transport/SSL outage loss; otherwise treat pure stall
    # compensation as hard-stall compensation (preserving pre-V26 unit-test compatibility).
    if extended > 0.0:
        excess_slow = _opt_float(gateway, "excess_slow_wait_seconds")
        if excess_slow is None:
            excess_slow = _opt_float(session, "excess_slow_wait_seconds") or 0.0
        if excess_slow > 0.0:
            est_slow_comp = min(extended, SLOW_WAIT_COMPENSATION_WEIGHT * excess_slow)
            return max(0.0, extended - est_slow_comp)
        return extended
    return 0.0


def _accepted_submissions_count(tools: Any) -> int:
    subs = getattr(tools, "submissions", ()) or ()
    return sum(
        1
        for item in subs
        if isinstance(item, Mapping)
        and isinstance(item.get("local_selection"), Mapping)
        and bool(item["local_selection"].get("passed"))
    )


def _resolve_local_queue_timeout_seconds(session: Any, *, gateway: Any | None = None) -> float:
    """Resolve awake seconds spent specifically in local limiter ``queue_timeout`` contention."""

    if gateway is not None:
        lqt_fn = getattr(gateway, "local_queue_timeout_seconds", None)
        if callable(lqt_fn):
            with contextlib.suppress(Exception):
                raw_lqt = float(lqt_fn())
                if math.isfinite(raw_lqt) and raw_lqt > 0.0:
                    return raw_lqt
    raw_sess_lqt = getattr(session, "local_queue_timeout_seconds", None)
    if (
        isinstance(raw_sess_lqt, (int, float))
        and not isinstance(raw_sess_lqt, bool)
        and math.isfinite(float(raw_sess_lqt))
    ):
        return max(0.0, float(raw_sess_lqt))
    return 0.0


def _provider_lost_seconds(session: Any, *, gateway: Any | None = None) -> float:
    """Session lost_seconds excluding pure local limiter ``queue_timeout`` contention."""

    stalled = max(0.0, float(getattr(session, "stalled_seconds", 0.0) or 0.0))
    lost = max(stalled, float(getattr(session, "lost_seconds", 0.0) or 0.0))
    local_q_timeout_s = _resolve_local_queue_timeout_seconds(session, gateway=gateway)
    return max(stalled, lost - min(local_q_timeout_s, max(0.0, lost - stalled)))


def _is_slow_stream_provider_starved(
    session: Any,
    tools: Any,
    budget: float,
    *,
    gateway: Any | None = None,
    has_passing_override: bool | None = None,
    status_override: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Delegate HTTP-200 slow-streaming / throttle / combined starvation detection to canonical ``episodes.outcome``."""

    telem = _gateway_telemetry(session, gateway)
    raw_answered = getattr(gateway, "answered", None) if gateway is not None else None
    if not isinstance(raw_answered, int) or isinstance(raw_answered, bool) or raw_answered <= 0:
        raw_answered = getattr(session, "answered_calls", None)
    if not isinstance(raw_answered, int) or isinstance(raw_answered, bool) or raw_answered <= 0:
        raw_answered = getattr(session, "llm_calls", None)
    answered_calls = int(raw_answered) if isinstance(raw_answered, int) and not isinstance(raw_answered, bool) else 0

    raw_tot = getattr(gateway, "tokens", None) if gateway is not None else None
    if not isinstance(raw_tot, int) or isinstance(raw_tot, bool) or raw_tot <= 0:
        raw_tot = getattr(session, "tokens", None)
    total_tokens = int(raw_tot) if isinstance(raw_tot, int) and not isinstance(raw_tot, bool) else 0

    if has_passing_override is not None:
        has_passing = bool(has_passing_override)
    else:
        final_fn = getattr(tools, "final", None)
        has_passing_sub = (
            (final_fn() is not None) if callable(final_fn) else (len(getattr(tools, "submissions", ()) or ()) > 0)
        )
        best_passing_fn = getattr(tools, "best_passing_eval", None)
        has_passing = bool(has_passing_sub or (callable(best_passing_fn) and best_passing_fn() is not None))

    has_split_telem = bool(
        gateway is not None
        or hasattr(session, "ttfb_excess_seconds")
        or hasattr(session, "stream_pause_seconds")
        or hasattr(session, "throttle_excess_seconds")
        or "output_tokens" in telem
        or "baseline_stream_tps" in telem
    )
    has_throttle_source = bool(
        gateway is not None
        or hasattr(session, "throttle_excess_seconds")
        or float(telem.get("throttle_excess_seconds") or 0.0) > 0.0
    )

    extended = max(0.0, float(getattr(session, "extended_seconds", 0.0) or 0.0))
    hard_comp = _resolved_hard_stall_compensated(session, gateway=gateway, extended=extended)
    lost = _provider_lost_seconds(session, gateway=gateway)
    payload: dict[str, Any] = {
        **telem,
        "status": status_override if status_override is not None else getattr(session, "status", None),
        "tool_loop_aborted": bool(
            getattr(session, "tool_loop_aborted", False)
            or (gateway is not None and getattr(gateway, "tool_loop_aborted", False))
        ),
        "termination_reason": str(getattr(session, "termination_reason", "") or ""),
        "answered_calls": answered_calls,
        "tokens": total_tokens,
        "stalled_seconds": float(getattr(session, "stalled_seconds", 0.0) or 0.0),
        "lost_seconds": lost,
        "extended_seconds": extended,
        "hard_stall_compensated_seconds": hard_comp,
        "local_evaluations": int(getattr(tools, "evaluations", 0) or 0),
        "submissions": len(getattr(tools, "submissions", ()) or ()),
        "accepted_submissions": _accepted_submissions_count(tools),
        "has_passing": has_passing,
        "has_split_telemetry": has_split_telem,
    }
    if not has_throttle_source:
        payload.pop("throttle_excess_seconds", None)
        payload.pop("throttle_compensated_seconds", None)

    starved = is_provider_starved(
        payload,
        budget_seconds=budget,
        baseline_stream_tps=telem.get("baseline_stream_tps"),
    )
    return starved, telem


def _resolve_sse_degenerate_aborts(
    session: Any,
    gateway: Any | None,
    telem: Mapping[str, Any],
    *,
    tool_loop_aborted: bool,
) -> int:
    """Resolve provider SSE token-repetition abort count cleanly isolated from ``_ToolLoopBreaker`` aborts."""

    if gateway is not None:
        raw_main = getattr(gateway, "main_sse_degenerate_aborts", None)
        if isinstance(raw_main, int) and not isinstance(raw_main, bool):
            return max(0, raw_main)
        raw_sse = getattr(gateway, "sse_degenerate_aborts", None)
        if isinstance(raw_sse, int) and not isinstance(raw_sse, bool):
            return max(0, raw_sse)
    for key in ("main_sse_degenerate_aborts", "sse_degenerate_aborts"):
        val = telem.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    raw_sess_sse = getattr(session, "sse_degenerate_aborts", None)
    if isinstance(raw_sess_sse, int) and not isinstance(raw_sess_sse, bool):
        return max(0, raw_sess_sse)
    # Legacy/stub fallback when only ``session.degenerate_aborts`` is present: strictly exclude tool_loop_aborted.
    if tool_loop_aborted:
        return 0
    raw_deg = getattr(session, "degenerate_aborts", 0)
    return max(0, int(raw_deg)) if isinstance(raw_deg, int) and not isinstance(raw_deg, bool) else 0


def _uncompensated_provider_slow_delay(telem: Mapping[str, Any]) -> float:
    """Uncompensated true provider slow-stream delay (TTFB excess + intra-stream pauses + calibrated
    active SSE throttling, minus slow-wait & throttle compensations; strictly 0.0 for healthy thinking)."""

    stall_wait = float(telem.get("ttfb_excess_seconds") or 0.0) + float(telem.get("stream_pause_seconds") or 0.0)
    throttle_excess = float(telem.get("throttle_excess_seconds") or 0.0)
    slow_comp = float(telem.get("slow_wait_compensated_seconds") or 0.0)
    throttle_comp = float(telem.get("throttle_compensated_seconds") or 0.0)
    return max(0.0, (stall_wait + throttle_excess) - (slow_comp + throttle_comp))


def _is_combined_provider_starved(
    session: Any,
    tools: Any,
    budget: float,
    *,
    gateway: Any | None = None,
    telem: Mapping[str, Any] | None = None,
    has_passing_override: bool | None = None,
) -> tuple[bool, float, float, float]:
    """Delegate combined uncompensated hard-stall + slow-stream/throttle delay check to ``outcome.py`` SSoT."""

    if has_passing_override is not None:
        has_passing = bool(has_passing_override)
    else:
        final_fn = getattr(tools, "final", None)
        has_passing_sub = (
            (final_fn() is not None) if callable(final_fn) else (len(getattr(tools, "submissions", ()) or ()) > 0)
        )
        best_passing_fn = getattr(tools, "best_passing_eval", None)
        has_passing = bool(has_passing_sub or (callable(best_passing_fn) and best_passing_fn() is not None))

    extended = max(0.0, float(getattr(session, "extended_seconds", 0.0) or 0.0))
    hard_comp = _resolved_hard_stall_compensated(session, gateway=gateway, extended=extended)
    lost = _provider_lost_seconds(session, gateway=gateway)
    resolved_telem = telem if telem is not None else _gateway_telemetry(session, gateway)
    payload: dict[str, Any] = {
        **resolved_telem,
        "status": getattr(session, "status", None),
        "tool_loop_aborted": bool(
            getattr(session, "tool_loop_aborted", False)
            or (gateway is not None and getattr(gateway, "tool_loop_aborted", False))
        ),
        "termination_reason": str(getattr(session, "termination_reason", "") or ""),
        "stalled_seconds": float(getattr(session, "stalled_seconds", 0.0) or 0.0),
        "lost_seconds": lost,
        "extended_seconds": extended,
        "hard_stall_compensated_seconds": hard_comp,
        "has_passing": has_passing,
    }
    return combined_provider_loss(
        payload,
        budget_seconds=budget,
        has_passing_override=has_passing,
    )


def _provider_starved(
    session: Session,
    tools: EpisodeTools,
    budget: float,
    *,
    gateway: Any | None = None,
    workspace_edited: bool = False,
    has_passing_override: bool | None = None,
) -> str | None:
    """Return a stall diagnostic when uncompensated hard provider stalls, transport/SSL outage bursts,
    queueing, provider SSE repetition aborts, or slow-streaming starvation invalidated an episode."""

    extended = max(0.0, float(getattr(session, "extended_seconds", 0.0) or 0.0))
    hard_comp = _resolved_hard_stall_compensated(session, gateway=gateway, extended=extended)
    provider_lost = _provider_lost_seconds(session, gateway=gateway)
    uncompensated = max(0.0, provider_lost - hard_comp)
    comp_note = f" ({hard_comp:.0f}s hard-stall compensated)" if hard_comp > 0 else ""
    if uncompensated > STALL_SHARE * budget:
        if provider_lost > session.stalled_seconds + 0.5:
            queued = float(getattr(session, "queued_seconds", 0.0) or 0.0)
            return (f"provider stalls and upstream queueing kept the agent from working for "
                    f"{provider_lost:.0f} of its {budget:.0f} seconds "
                    f"(stalled {session.stalled_seconds:.0f}s, queued {queued:.0f}s{comp_note})")
        return (f"failed model calls kept the agent from working for "
                f"{session.stalled_seconds:.0f} of its {budget:.0f} seconds{comp_note}")
    exit_code = getattr(session, "exit_code", None)
    if ((session.status == "timeout" or exit_code not in (0, None))
            and tools.evaluations == 0 and len(tools.submissions) == 0
            and uncompensated >= ZERO_PROGRESS_STALL_SHARE * budget):
        ending = "to timeout" if session.status == "timeout" else f"to exit code {exit_code}"
        if provider_lost > session.stalled_seconds + 0.5:
            return (f"provider stalls and upstream queueing ({provider_lost:.0f} of {budget:.0f} seconds) "
                    f"starved the episode {ending} before any local evaluation or submission")
        return (f"provider stalls ({session.stalled_seconds:.0f} of {budget:.0f} seconds) "
                f"starved the episode {ending} before any local evaluation or submission")
    if has_passing_override is not None:
        has_passing = bool(has_passing_override)
        has_scored_passing = bool(has_passing_override)
    else:
        final_fn = getattr(tools, "final", None)
        has_passing_sub = (final_fn() is not None) if callable(final_fn) else (len(tools.submissions) > 0)
        best_passing_fn = getattr(tools, "best_passing_eval", None)
        has_clean_kept_start = bool(
            session.status == "finished"
            and exit_code in (0, None)
            and getattr(tools, "start", None) is not None
            and (
                getattr(tools, "kept_start", None) is not None
                or (
                    int(getattr(tools, "evaluations", 0) or 0) >= 1
                    and bool(str(getattr(session, "final_text", "") or "").strip())
                )
            )
        )
        has_passing = bool(
            has_passing_sub
            or has_clean_kept_start
            or (callable(best_passing_fn) and best_passing_fn() is not None)
        )
        # Auto-ratchet runs ONLY on wall_timeout; for finished/crashed episodes without a passing submission,
        # un-submitted local evals are never scored (except explicit clean exit=0 keep_start).
        has_scored_passing = has_passing if session.status == "timeout" else (has_passing_sub or has_clean_kept_start)
    if (session.status == "timeout" and not has_passing
            and uncompensated >= NO_SUBMISSION_TIMEOUT_STALL_SHARE * budget
            and provider_lost >= NO_SUBMISSION_TIMEOUT_LOST_SHARE * budget):
        if provider_lost > session.stalled_seconds + 0.5:
            queued = float(getattr(session, "queued_seconds", 0.0) or 0.0)
            return (f"provider stalls and upstream queueing ({provider_lost:.0f} of {budget:.0f} seconds; "
                    f"stalled {session.stalled_seconds:.0f}s, queued {queued:.0f}s{comp_note}) "
                    "starved the episode to timeout without a passing submission")
        return (f"provider stalls ({session.stalled_seconds:.0f} of {budget:.0f} seconds{comp_note}) "
                "starved the episode to timeout without a passing submission")
    failed_calls = int(getattr(session, "failed_calls", 0) or 0)
    upstream_error = str(getattr(session, "upstream_error", "") or "")
    if not has_scored_passing:
        if uncompensated > NO_SUBMISSION_HARD_STALL_SHARE * budget:
            return (
                f"uncompensated hard provider stalls ({uncompensated:.0f}s of {budget:.0f}s budget; "
                f"lost {provider_lost:.0f}s{comp_note}, status={session.status}) "
                "crippled the episode without a passing submission"
            )
        if (
            failed_calls >= NO_SUBMISSION_OUTAGE_FAILED_CALLS
            and provider_lost > NO_SUBMISSION_OUTAGE_LOST_SHARE * budget
        ):
            return (
                f"severe provider outage burst ({failed_calls} failed calls, {provider_lost:.0f}s lost "
                f"of {budget:.0f}s budget, status={session.status}) "
                "crippled the episode without a passing submission"
            )
        is_crashed = (
            session.status == "crashed"
            or (exit_code not in (0, None) and session.status not in ("finished", "interrupted"))
        )
        if (
            is_crashed
            and failed_calls >= CRASHED_TRANSPORT_FAILED_CALLS
            and _is_transport_or_upstream_error(upstream_error)
        ):
            return (
                f"upstream transport/SSL outage crashed the episode ({failed_calls} failed calls, "
                f"lost {provider_lost:.0f}s, error={upstream_error[:160]}) without a passing submission"
            )
    slow_starved, telem = _is_slow_stream_provider_starved(
        session,
        tools,
        budget,
        gateway=gateway,
        has_passing_override=has_passing,
    )
    tool_loop_aborted = bool(
        getattr(session, "tool_loop_aborted", False)
        or (gateway is not None and getattr(gateway, "tool_loop_aborted", False))
        or str(getattr(session, "status", "") or "").strip().lower() == "tool_loop_aborted"
        or str(getattr(session, "termination_reason", "") or "").strip().lower() == "tool_loop_aborted"
    )
    zero_eval_zero_sub = (
        tools.evaluations == 0
        and len(tools.submissions) == 0
        and getattr(tools, "kept_start", None) is None
    )
    sse_deg = _resolve_sse_degenerate_aborts(session, gateway, telem, tool_loop_aborted=tool_loop_aborted)
    last_was_sse_deg = bool(telem.get("last_chat_was_sse_degenerate"))
    sse_graceful_stops = int(telem.get("sse_degenerate_graceful_stops") or 0)
    elapsed_s = float(getattr(session, "seconds", 0.0) or 0.0)
    if not tool_loop_aborted and zero_eval_zero_sub and sse_deg >= 1:
        early_exit = budget > 0.0 and 0.0 < elapsed_s < EARLY_SSE_DEGENERATE_BUDGET_SHARE * budget
        non_finished = str(getattr(session, "status", "") or "").strip().lower() != "finished"
        if (
            last_was_sse_deg
            or (sse_deg >= 2 and not workspace_edited)
            or (non_finished and not workspace_edited)
            or (early_exit and not workspace_edited)
        ):
            return (
                f"provider SSE repetition abort ({sse_deg} degenerate stream abort(s), "
                f"status={session.status}, elapsed={elapsed_s:.0f}s of {budget:.0f}s budget) "
                "terminated the episode before any local evaluation or submission"
            )
    if (
        not tool_loop_aborted
        and not zero_eval_zero_sub
        and not has_scored_passing
        and getattr(tools, "kept_start", None) is None
        and sse_deg >= 1
        and last_was_sse_deg
        and sse_graceful_stops >= 1
        and str(getattr(session, "status", "") or "").strip().lower() == "finished"
    ):
        # Exploratory non-passing evaluate_local occurred, then the session exited cleanly (code 0) via
        # SSE graceful stop with starvation or <CONTINUE_SHARE (35%) time remaining (blocking follow-up rescue).
        timeout_starved, _ = _is_slow_stream_provider_starved(
            session,
            tools,
            budget,
            gateway=gateway,
            has_passing_override=False,
            status_override="timeout",
        )
        uncomp_slow_sse = _uncompensated_provider_slow_delay(telem)
        late_no_followup = budget > 0.0 and elapsed_s >= (1.0 - CONTINUE_SHARE) * budget
        had_starvation = bool(
            timeout_starved
            or uncompensated >= ZERO_PROGRESS_STALL_SHARE * budget
            or uncomp_slow_sse >= 0.15 * budget
            or (late_no_followup and (sse_deg >= 2 or uncompensated > 0.0 or uncomp_slow_sse > 0.0))
        )
        if had_starvation:
            return (
                f"provider SSE repetition abort ({sse_deg} degenerate stream abort(s), "
                f"{sse_graceful_stops} graceful stop(s), status={session.status}, "
                f"elapsed={elapsed_s:.0f}s of {budget:.0f}s budget) "
                "terminated the episode with no passing submission"
            )
    combined_starved, uncomp_hard, uncomp_slow, combined_loss = _is_combined_provider_starved(
        session,
        tools,
        budget,
        gateway=gateway,
        telem=telem,
        has_passing_override=has_passing,
    )
    if combined_starved and (
        combined_loss > STALL_SHARE * budget
        or (zero_eval_zero_sub and not workspace_edited)
    ):
        return (
            f"combined uncompensated provider stalls and slow-stream delay "
            f"({combined_loss:.0f}s of {budget:.0f}s budget: hard={uncomp_hard:.0f}s, "
            f"slow_stall={uncomp_slow:.0f}s) starved the episode to timeout without a passing submission"
        )
    if (
        slow_starved
        and zero_eval_zero_sub
        and not workspace_edited
    ):
        slow_calls = int(telem["slow_call_count"])
        stall_wait = float(telem["ttfb_excess_seconds"]) + float(telem["stream_pause_seconds"])
        tps = telem.get("streaming_tokens_per_sec")
        uncomp_slow = float(telem.get("uncompensated_excess_slow_wait_seconds") or 0.0)
        detail_txt = (
            f"ttfb_excess+stream_pause={stall_wait:.0f}s"
            if stall_wait > 0.0
            else f"throughput={float(tps):.1f} tok/s, uncompensated_slow={uncomp_slow:.0f}s"
            if (isinstance(tps, (int, float)) and uncomp_slow > 0.0)
            else f"throughput={float(tps):.1f} tok/s"
            if isinstance(tps, (int, float))
            else f"uncompensated_slow={uncomp_slow:.0f}s"
            if uncomp_slow > 0.0
            else f"{float(telem['excess_slow_wait_seconds']):.0f}s slow wait"
        )
        return (
            f"provider slow-stream starvation ({slow_calls} slow LLM calls, "
            f"{detail_txt} of {budget:.0f}s budget) "
            "starved the episode to timeout before any local evaluation, submission, or workspace edit"
        )
    return None


_SUBSTANTIVE_EDIT_MIN_CHARS = 16


def _strip_python_comments_and_ws(source: str) -> str:
    """Normalize a Python file by removing comments and whitespace for trivial-edit detection."""

    lines: list[str] = []
    for raw_line in source.splitlines():
        code, _, _comment = raw_line.partition("#")
        stripped = "".join(code.split())
        if stripped:
            lines.append(stripped)
    return "".join(lines)


def _is_substantive_workspace_edit(start_dir: Path | None, ws_dir: Path) -> bool:
    """Return True only when ``ws_dir`` differs substantively from ``start_dir`` (ignoring 1-byte/whitespace/
    comment-only touches so a 1-byte edit cannot defeat slow-stream ``infra_failed`` classification)."""

    if start_dir is None or not start_dir.is_dir():
        return True
    if not ws_dir.is_dir():
        return False

    def _rel_files(root_dir: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for path in root_dir.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(root_dir).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root_dir).parts):
                continue
            out[rel] = path
        return out

    start_files = _rel_files(start_dir)
    ws_files = _rel_files(ws_dir)
    total_norm_delta = 0
    for rel in sorted(set(start_files.keys()) ^ set(ws_files.keys())):
        target_p = ws_files.get(rel) or start_files.get(rel)
        if target_p is not None:
            try:
                raw_txt = target_p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            norm_txt = _strip_python_comments_and_ws(raw_txt) if rel.endswith(".py") else "".join(raw_txt.split())
            total_norm_delta += len(norm_txt)
            if total_norm_delta >= _SUBSTANTIVE_EDIT_MIN_CHARS:
                return True

    for rel in sorted(set(start_files.keys()) & set(ws_files.keys())):
        ws_path = ws_files[rel]
        st_path = start_files[rel]
        try:
            ws_bytes = ws_path.read_bytes()
            st_bytes = st_path.read_bytes()
        except OSError:
            continue
        if ws_bytes == st_bytes:
            continue
        if rel.endswith(".py"):
            ws_txt = ws_bytes.decode("utf-8", errors="replace")
            st_txt = st_bytes.decode("utf-8", errors="replace")
            try:
                if ast.dump(ast.parse(ws_txt), include_attributes=False) == ast.dump(
                    ast.parse(st_txt), include_attributes=False
                ):
                    continue
            except SyntaxError:
                pass
            ws_norm = _strip_python_comments_and_ws(ws_txt)
            st_norm = _strip_python_comments_and_ws(st_txt)
            if ws_norm == st_norm:
                continue
            # Count symmetric non-whitespace change characters (prefix/suffix trimmed)
            lo = 0
            max_lo = min(len(ws_norm), len(st_norm))
            while lo < max_lo and ws_norm[lo] == st_norm[lo]:
                lo += 1
            hi_ws, hi_st = len(ws_norm), len(st_norm)
            while hi_ws > lo and hi_st > lo and ws_norm[hi_ws - 1] == st_norm[hi_st - 1]:
                hi_ws -= 1
                hi_st -= 1
            total_norm_delta += max(hi_ws - lo, hi_st - lo)
        else:
            ws_norm = "".join(ws_bytes.decode("utf-8", errors="replace").split())
            st_norm = "".join(st_bytes.decode("utf-8", errors="replace").split())
            if ws_norm == st_norm:
                continue
            total_norm_delta += max(abs(len(ws_norm) - len(st_norm)), 1 if ws_norm != st_norm else 0)
        if total_norm_delta >= _SUBSTANTIVE_EDIT_MIN_CHARS:
            return True
    return False


def _follow_up(tools: EpisodeTools, *, deadline: float, minutes: float,
               deadline_fn: Callable[[], float | None] | None = None,
               provider_stalled_fn: Callable[[], bool] | None = None,
               max_ref_local: float | None = None,
               sse_degenerate_fn: Callable[[], bool] | None = None,
               on_sse_recovery_reset: Callable[[], None] | None = None):
    """Prompts for follow-up sessions: agents tend to stop early, so the rest of the time would go unused.

    A follow-up is a fresh DSH session in the same workspace: it sees the files, the submissions (task_info)
    and the previous session's final reply, which this prompt carries. Every harness version gets the same.
    A follow-up that neither evaluates nor submits ends the series: the agent judged itself done, and further
    sessions only repeat its report.
    """

    started_at = [-1]  # local evaluations + submissions when the latest follow-up started
    last_best: list[float | None] = [None]  # best local score at previous continuation (diminishing-returns guard)
    raw_base_gpu_ext = getattr(tools, "gpu_tool_extended_seconds", 0.0)
    base_gpu_ext = (
        max(0.0, float(raw_base_gpu_ext))
        if isinstance(raw_base_gpu_ext, (int, float))
        and not isinstance(raw_base_gpu_ext, bool)
        and math.isfinite(float(raw_base_gpu_ext))
        else 0.0
    )

    def ask(n: int, reply: str) -> str | None:
        resolved_dl = deadline_fn() if deadline_fn is not None else None
        if resolved_dl is not None:
            current_dl = float(resolved_dl)
        else:
            raw_cur_gpu_ext = getattr(tools, "gpu_tool_extended_seconds", 0.0)
            cur_gpu_ext = (
                max(0.0, float(raw_cur_gpu_ext))
                if isinstance(raw_cur_gpu_ext, (int, float))
                and not isinstance(raw_cur_gpu_ext, bool)
                and math.isfinite(float(raw_cur_gpu_ext))
                else base_gpu_ext
            )
            current_dl = float(deadline) + max(0.0, cur_gpu_ext - base_gpu_ext)
        left = current_dl - clock.now()
        fresh = getattr(tools, "fresh_evaluations", tools.evaluations)
        work = fresh + len(tools.submissions)
        if n > MAX_CONTINUATIONS or left < CONTINUE_SHARE * minutes * 60 or work == started_at[0]:
            return None
        best = tools.best_local()
        final_sub = tools.final()
        if final_sub is not None and left < CONTINUE_MIN_SECONDS_WITH_SUB:
            return None
        if final_sub is not None and provider_stalled_fn is not None and provider_stalled_fn():
            return None
        eff_ref = _resolve_max_ref_local(tools, max_ref_local)
        if final_sub is None and _deliberate_strong_template_keep(
            tools, reply, left=left, minutes=minutes, max_ref_local=eff_ref
        ):
            return None
        # Guard against strong-template episodes stuck in long bash-only loops without a single local eval:
        # forcing another session after >=60% of budget was spent with zero progress wastes wall-clock time.
        if (
            final_sub is None
            and tools.evaluations == 0
            and len(tools.submissions) == 0
            and minutes > 0
            and (float(minutes) * 60.0 - float(left)) >= STRONG_START_STUCK_ELAPSED_SHARE * float(minutes) * 60.0
        ):
            start_info = getattr(tools, "start", None)
            start_score = ((start_info or {}).get("local") or {}).get("score") if isinstance(start_info, dict) else None
            stuck_floor = max(STRONG_START_KEEP_SCORE, _weak_start_floor(eff_ref))
            if (
                isinstance(start_info, dict)
                and start_info.get("healthy")
                and isinstance(start_score, (int, float))
                and not isinstance(start_score, bool)
                and math.isfinite(float(start_score))
                and float(start_score) >= stuck_floor
            ):
                return None

        def _entry_score(item: dict[str, Any] | None) -> float | None:
            if not isinstance(item, dict):
                return None
            sel = item.get("local_selection") or {}
            if isinstance(sel.get("walk_forward_score"), (int, float)):
                return float(sel["walk_forward_score"])
            loc = item.get("local") or {}
            if isinstance(loc.get("score"), (int, float)):
                return float(loc["score"])
            return None

        tracked_score = _entry_score(final_sub)
        if tracked_score is None:
            tracked_score = _entry_score(best)

        def _extract_unique_eval_scores() -> list[float]:
            raw_list = getattr(tools, "_unique_eval_scores", None)
            if not raw_list:
                return []
            out_scores: list[float] = []
            for item in raw_list:
                val = item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else item
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    out_scores.append(float(val))
            return out_scores

        def _extract_unique_eval_deltas() -> list[float]:
            raw_list = getattr(tools, "_unique_eval_deltas", None)
            if not raw_list:
                return []
            out_deltas: list[float] = []
            for item in raw_list:
                val = item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else item
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    out_deltas.append(float(val))
            return out_deltas

        def _start_local_score() -> float | None:
            start_info = getattr(tools, "start", None)
            if not isinstance(start_info, dict) or not start_info.get("healthy"):
                return None
            raw_s = (start_info.get("local") or {}).get("score")
            if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and math.isfinite(float(raw_s)):
                return float(raw_s)
            return None

        def _paired_uq_se() -> float | None:
            for item in (final_sub, best):
                if isinstance(item, dict):
                    sel = item.get("local_selection") or {}
                    for key in ("se_uq_paired", "se_wf_paired", "se_paired"):
                        raw = sel.get(key)
                        if (
                            isinstance(raw, (int, float))
                            and not isinstance(raw, bool)
                            and math.isfinite(float(raw))
                            and float(raw) > 1e-9
                        ):
                            return float(raw)
            for attr in ("last_se_uq_paired", "se_uq_paired"):
                raw_attr = getattr(tools, attr, None)
                if (
                    isinstance(raw_attr, (int, float))
                    and not isinstance(raw_attr, bool)
                    and math.isfinite(float(raw_attr))
                    and float(raw_attr) > 1e-9
                ):
                    return float(raw_attr)
            return None

        weak_floor = _weak_start_floor(eff_ref)
        strong_exit_floor = _strong_start_early_exit_floor(eff_ref)
        start_s = _start_local_score()
        healthy_non_weak_start = start_s is not None and start_s >= weak_floor

        # Early-exit / diminishing-returns guard when no passing submission is locked yet (final_sub is None)
        # on a healthy non-weak start template: after >= 3 distinct-code local evals, if the last 2 distinct
        # evaluations both failed to beat the starting template beyond the paired-SE noise band, stop wasting turns.
        if n >= 1 and final_sub is None and healthy_non_weak_start and start_s is not None:
            unique_deltas = _extract_unique_eval_deltas()
            unique_scores = _extract_unique_eval_scores()
            if len(unique_deltas) >= 3 or len(unique_scores) >= 3:
                se_uq = _paired_uq_se()
                min_gain = (
                    max(DIMINISHING_RETURN_SE_FLOOR, DIMINISHING_RETURN_SE_MULT * se_uq)
                    if se_uq is not None
                    else DIMINISHING_RETURN_GAIN
                )
                if len(unique_deltas) >= 3:
                    if max(unique_deltas[-2:]) <= min_gain:
                        return None
                elif max(unique_scores[-2:]) <= start_s + min_gain:
                    return None

        # Early-exit / diminishing-returns guard starting at n >= 1 once a passing submission is locked:
        # 1) Stop if recent unique eval marginal gain falls inside c * SE_uq_paired noise band (fallback 0.005).
        # 2) Stop if final_sub already beat a strong starting template without recent gains.
        # 3) From n >= 2 onward, stop if the prior continuation made no meaningful gain on the selected submission.
        if n >= 1 and final_sub is not None:
            unique_deltas = _extract_unique_eval_deltas()
            unique_scores = _extract_unique_eval_scores()
            if len(unique_deltas) >= 3:
                recent_eval_gain = max(unique_deltas[-2:]) - max(unique_deltas[:-2])
            elif len(unique_deltas) == 2:
                recent_eval_gain = unique_deltas[-1] - unique_deltas[0]
            elif len(unique_scores) >= 3:
                recent_eval_gain = max(unique_scores[-2:]) - max(unique_scores[:-2])
            elif len(unique_scores) == 2:
                recent_eval_gain = unique_scores[-1] - unique_scores[0]
            else:
                recent_eval_gain = None
            se_uq = _paired_uq_se()
            min_gain = (
                max(DIMINISHING_RETURN_SE_FLOOR, DIMINISHING_RETURN_SE_MULT * se_uq)
                if se_uq is not None
                else DIMINISHING_RETURN_GAIN
            )
            has_recent_eval_gain = recent_eval_gain is not None and recent_eval_gain >= min_gain
            if recent_eval_gain is not None and not has_recent_eval_gain:
                return None
            sel = final_sub.get("local_selection") if isinstance(final_sub, dict) else None
            wf_delta = sel.get("walk_forward_delta") if isinstance(sel, dict) else None
            has_wf_delta = (
                isinstance(wf_delta, (int, float))
                and not isinstance(wf_delta, bool)
                and math.isfinite(float(wf_delta))
            )
            if has_wf_delta and tracked_score is not None:
                start_wf = tracked_score - float(wf_delta)
                strong_start = (
                    (start_s is not None and start_s >= strong_exit_floor)
                    or start_wf >= strong_exit_floor
                )
                beat_strong_start = strong_start and float(wf_delta) >= 0.0
            else:
                beat_strong_start = (
                    start_s is not None
                    and start_s >= strong_exit_floor
                    and (tracked_score is None or tracked_score >= start_s)
                )
            if beat_strong_start and not has_recent_eval_gain:
                return None
        if (n >= 2 and final_sub is not None and last_best[0] is not None
                and (tracked_score is None or tracked_score <= last_best[0] + 1e-6)):
            return None
        started_at[0] = work
        last_best[0] = tracked_score
        state = (f"现在评分用{tools.scored_text()}；已接受的提交里本地最好 {best['local']['score']:+.4f}。"
                 if best else f"还没有被接受的提交，现在评分用{tools.scored_text()}。")
        unique_digests = getattr(tools, "_unique_eval_digests", None)
        margin_fn = getattr(tools, "_effective_margin", None)
        if unique_digests is not None and callable(margin_fn):
            budget_line = (f"已做 {tools.evaluations} 次本地检验（{len(unique_digests)} 份不同代码），"
                           f"当前有效替换门槛 {margin_fn(len(unique_digests)):+.4f}。")
        else:
            budget_line = ""
        better_key = ("双折均分（walk_forward_score）更高" if tools.selection_policy == "walk_forward/1"
                      else "本地总分更高")
        keep_start_guidance = (
            "若在起始模板上做过 2 次局部增量改动仍未过替换门槛，可对照 `notes/start_backup/` 直接尝试一次干净重写"
            "（无通过提交时裁判会自动保留起始模板保底，无回退风险）；"
            "若充分验证后的改动均无法超越当前有效起始模板，"
            "请直接调用 `keep_start(reason)` 干净结束本回合，避免继续空转。"
            if (final_sub is None and healthy_non_weak_start)
            else ""
        )
        sse_recovered_exit = bool(callable(sse_degenerate_fn) and sse_degenerate_fn())
        if sse_recovered_exit and callable(on_sse_recovery_reset):
            with contextlib.suppress(Exception):
                on_sse_recovery_reset()
        prior_reply_block = (
            [
                "",
                "注意：上一段会话因上游流式输出陷入复读循环而被网关截断退出（已自动清理复读上下文，避免污染本段对话）。"
                "工作区文件与已有进展均完整保留，请先快速检查 `submission/` 与 `notes/` 的当前状态，"
                "然后直接推进模型构建、调用 `evaluate_local` 验证并通过门槛后 `submit` 锁定。",
            ]
            if sse_recovered_exit
            else ["", "上一段会话的最终回复（节选）：", "", reply.strip()[-2500:] or "（没有）"]
        )
        return "\n".join([
            f"这是同一个回合的第 {n + 1} 段会话。上一段会话已经结束，但这个回合真实还剩 {left / 60:.1f} 分钟"
            f"（共 {minutes:g} 分钟，以工具返回的 minutes_left 为准，勿凭步数猜时间）。"
            f"工作区文件和提交都还在。{state}{budget_line}",
            "不必从头重读 TASK.md；直接接着上一段进展改进，优先做结构性或新特征改动而非在本地单窗上反复调标量系数，"
            f"在拟合期内部多个滚动窗口上验证后再用 evaluate_local 确认；"
            f"每次通过替换门槛且{better_key}时立即 submit 锁定（未过门槛切勿额外 submit）。"
            f"{keep_start_guidance}"
            f"{selection_rule_text(tools.selection_policy)}"
            "严禁使用 `sleep` 轮询后台任务；截止前留出时间用 note 记录关键数字并写中文最终回复。",
            *prior_reply_block,
        ])

    return ask


BUDGET_HINT_MIDPOINT_ZERO_EVAL_SHARE = 0.50
BUDGET_HINT_TOKEN_WARN_SHARE = 0.25
BUDGET_HINT_WARN_SHARE = 0.25
BUDGET_HINT_WARN_MAX_SECONDS = 360.0
BUDGET_HINT_URGENT_SHARE = 0.10
BUDGET_HINT_URGENT_MAX_SECONDS = 120.0


def _token_budget_status(tools: Any, gateway: Any | None) -> tuple[int, int] | None:
    """Return ``(tokens_left, token_budget)`` on the metered budget when available, else None."""

    if gateway is not None:
        tb = getattr(gateway, "token_budget", None)
        met = getattr(gateway, "metered", None)
        if (
            isinstance(tb, int)
            and not isinstance(tb, bool)
            and tb > 0
            and isinstance(met, int)
            and not isinstance(met, bool)
            and met >= 0
        ):
            return max(0, tb - met), tb
    usage_fn = getattr(tools, "usage", None)
    if callable(usage_fn):
        with contextlib.suppress(Exception):
            u = usage_fn()
            if isinstance(u, Mapping):
                used = u.get("tokens_used")
                left = u.get("tokens_left")
                if (
                    isinstance(used, int)
                    and not isinstance(used, bool)
                    and isinstance(left, int)
                    and not isinstance(left, bool)
                    and used >= 0
                    and left >= 0
                    and (used + left) > 0
                ):
                    return left, used + left
    return None


def _make_budget_hint_callback(
    tools: EpisodeTools,
    *,
    base_budget: float,
    deadline_fn: Callable[[], float | None] | None = None,
    fallback_deadline: Callable[[], float] | None = None,
    gateway: Any | None = None,
    max_ref_local: float | None = None,
) -> Callable[[], str | None]:
    """One-shot budget, mid-episode zero-eval checkpoint, token-budget, and early LLM-wait pacing hints
    injected into trailing non-MCP tool turns.

    Fires at most once for early high LLM-wait pacing (``llm_wait / elapsed > 0.85``), at most once for
    a mid-episode zero-eval checkpoint (``< 50%`` wall remaining with ``0`` ``evaluate_local`` calls and
    no submission/``keep_start``), at most once when remaining metered token budget hits ``<= 25%``, at
    most once at ``<= 25%`` wall (capped at 6 min), and at most once at ``<= 10%`` wall (capped at 2 min).
    """

    budget = max(0.0, float(base_budget))
    warn_window = min(BUDGET_HINT_WARN_MAX_SECONDS, BUDGET_HINT_WARN_SHARE * budget)
    urgent_window = min(BUDGET_HINT_URGENT_MAX_SECONDS, BUDGET_HINT_URGENT_SHARE * budget)
    midpoint_window = BUDGET_HINT_MIDPOINT_ZERO_EVAL_SHARE * budget
    lock = threading.Lock()
    state = {"warn": False, "urgent": False, "midpoint_zero_eval": False, "token_warn": False}
    last_prev_state: list[dict[str, bool] | None] = [None]

    def _rollback() -> None:
        with lock:
            prev = last_prev_state[0]
            if prev is not None:
                state.update(prev)
                last_prev_state[0] = None

    def _hint() -> str | None:
        with lock:
            last_prev_state[0] = None
        if budget <= 0.0:
            return None
        now_awake = clock.now()
        dl_val = deadline_fn() if callable(deadline_fn) else None
        if dl_val is None:
            if callable(fallback_deadline):
                dl_val = fallback_deadline()
            else:
                cur_fn = getattr(tools, "_current_deadline", None)
                dl_val = cur_fn() if callable(cur_fn) else getattr(tools, "deadline", None)
        if dl_val is None:
            return None
        left = float(dl_val) - now_awake
        if left <= 0.0:
            return None
        tier: str | None = None
        with lock:
            if left <= urgent_window and not state["urgent"]:
                last_prev_state[0] = dict(state)
                state["urgent"] = True
                state["warn"] = True
                state["midpoint_zero_eval"] = True
                tier = "urgent"
            elif left <= warn_window and not state["warn"]:
                last_prev_state[0] = dict(state)
                state["warn"] = True
                state["midpoint_zero_eval"] = True
                tier = "warn"
        tok_status = _token_budget_status(tools, gateway)
        tok_clause = ""
        if tok_status is not None:
            tok_left, tok_total = tok_status
            tok_pct = 100.0 * float(tok_left) / float(tok_total)
            tok_clause = f"、Token 余量 {tok_pct:.0f}%"
        if tier is None:
            if gateway is not None:
                consume_fn = getattr(gateway, "consume_early_pacing_hint", None)
                if callable(consume_fn):
                    early = consume_fn(now_awake, base_budget=budget)
                    if early:
                        # Never suppress the 50% zero-eval midpoint checkpoint when early pacing fires.
                        return str(early)
            mins = left / 60.0
            has_sub = tools.final() is not None
            evals = int(getattr(tools, "evaluations", 0) or 0)
            kept_start = getattr(tools, "kept_start", None) is not None
            if tok_status is not None:
                tok_left, tok_total = tok_status
                if tok_left <= BUDGET_HINT_TOKEN_WARN_SHARE * float(tok_total):
                    emit_tok = False
                    with lock:
                        if not state["token_warn"]:
                            last_prev_state[0] = dict(state)
                            state["token_warn"] = True
                            if evals == 0:
                                state["midpoint_zero_eval"] = True
                            emit_tok = True
                    if emit_tok:
                        tok_pct = 100.0 * float(tok_left) / float(tok_total)
                        if has_sub:
                            return (
                                f"[ecogym Token 预算提醒 · 剩余 {tok_pct:.0f}%，墙钟剩 {mins:.1f} 分钟] "
                                f"已锁定合格提交（{tools.scored_text()}）。"
                                "耗尽 Token 预算会立即终止会话，"
                                "请尽快收尾并调用 mcp__ecogym__note 记录要点与输出中文最终回复。"
                            )
                        return (
                            f"[ecogym Token 预算提醒 · 剩余 {tok_pct:.0f}%，墙钟剩 {mins:.1f} 分钟] "
                            f"当前尚无合格提交（已做 {evals} 次 evaluate_local）；"
                            "注意：耗尽 Token 预算会立即拒绝调用且不触发自动兜底。"
                            "请立即停止长篇离线 bash 探索，尽快将最佳改动调用 mcp__ecogym__evaluate_local 验证，"
                            "通过替换门槛后立刻 mcp__ecogym__submit 锁定"
                            "（或确认无法超越有效起始模板时调用 mcp__ecogym__keep_start）。"
                        )
            if left < midpoint_window and evals == 0 and not has_sub and not kept_start:
                emit_mid = False
                with lock:
                    if not state["midpoint_zero_eval"]:
                        last_prev_state[0] = dict(state)
                        state["midpoint_zero_eval"] = True
                        emit_mid = True
                if emit_mid:
                    free_fn = getattr(tools, "_ladder_free_evals", None)
                    eff_free = int(free_fn()) if callable(free_fn) else LADDER_FREE_EVALS
                    start_info = getattr(tools, "start", None)
                    raw_s = (
                        ((start_info or {}).get("local") or {}).get("score")
                        if isinstance(start_info, dict)
                        else None
                    )
                    start_s = (
                        float(raw_s)
                        if isinstance(raw_s, (int, float))
                        and not isinstance(raw_s, bool)
                        and math.isfinite(float(raw_s))
                        else None
                    )
                    can_keep_fn = getattr(tools, "can_zero_eval_keep_start", None)
                    if callable(can_keep_fn):
                        can_zero_eval_keep = bool(can_keep_fn())
                    else:
                        eff_ref = _resolve_max_ref_local(tools, max_ref_local)
                        keep_floor = _keep_start_strong_floor(eff_ref)
                        can_zero_eval_keep = bool(
                            isinstance(start_info, dict)
                            and start_info.get("healthy")
                            and start_s is not None
                            and start_s >= keep_floor - 1e-12
                        )
                    if not can_zero_eval_keep:
                        return (
                            f"[ecogym 中段检查点 · 已过半程，剩 {mins:.1f} 分钟{tok_clause}] "
                            f"当前仍为 0 次 evaluate_local（前 {eff_free} 次不同代码检验免费、无 Ladder 抬升），"
                            "且起始模板为朴素/弱基线（未达到 0-eval keep_start 门槛）。"
                            "请立即停止纯离线 bash 循环，先将第一版干净有效模型提交给 "
                            "mcp__ecogym__evaluate_local 实测，"
                            "通过替换门槛后立刻 mcp__ecogym__submit 锁定保底里程碑，再继续增量迭代。"
                        )
                    return (
                        f"[ecogym 中段检查点 · 已过半程，剩 {mins:.1f} 分钟{tok_clause}] "
                        f"当前仍为 0 次 evaluate_local（前 {eff_free} 次不同代码检验免费、无 Ladder 抬升；"
                        f"起始模板本地 {start_s:+.4f}）。"
                        "避免整回合纯跑 bash 却零次检验：请立即将最有把握的改动调用 mcp__ecogym__evaluate_local "
                        "核验真实双折与反事实探针；若多窗离线实验已充分证实难以超越当前强起始模板，"
                        "可直接调用 mcp__ecogym__keep_start(reason) 干净收尾，勿继续空转。"
                    )
            return None
        mins = left / 60.0
        has_sub = tools.final() is not None
        if has_sub:
            scored_txt = tools.scored_text()
            if tier == "urgent":
                return (
                    f"[ecogym 预算提醒 · 仅剩 {mins:.1f} 分钟{tok_clause}] 已锁定合格提交（{scored_txt}）。"
                    "请立即停止新的 bash 探索，尽快调用 mcp__ecogym__note 记录关键发现并输出中文最终回复。"
                )
            return (
                f"[ecogym 预算提醒 · 剩 {mins:.1f} 分钟{tok_clause}] 已锁定合格提交（{scored_txt}）。"
                "请以本提示与 MCP 工具 minutes_left 为准（勿凭步数猜测时间），控制后续实验规模并留出收尾时间。"
            )
        evals = int(getattr(tools, "evaluations", 0) or 0)
        if tier == "urgent":
            return (
                f"[ecogym 预算告急 · 仅剩 {mins:.1f} 分钟{tok_clause}] "
                f"当前尚无已锁定的合格提交（已做 {evals} 次 evaluate_local）！"
                "请立即停止 bash 循环，立刻将已验证最佳改动调用 mcp__ecogym__evaluate_local 确认并在通过替换门槛后"
                "立即 mcp__ecogym__submit 锁定，然后用 mcp__ecogym__note 收尾并输出中文最终回复。"
            )
        return (
            f"[ecogym 预算提醒 · 剩 {mins:.1f} 分钟{tok_clause}] "
            f"当前尚无已锁定的合格提交（已做 {evals} 次 evaluate_local）。"
            "请以本提示与 MCP 工具 minutes_left 为准（勿凭步数猜测时间）：尽快将最有把握的候选调用 "
            "mcp__ecogym__evaluate_local 确认，通过替换门槛后立即 mcp__ecogym__submit 锁定。"
        )

    _hint.rollback = _rollback  # type: ignore[attr-defined]
    return _hint


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    task: str
    harness: str = "seed"
    minutes: float = 45.0
    tokens: int = 5_000_000  # cost-weighted, see ecogym.episodes.gateway
    model: str | None = None  # pin the model; None uses the harness's choice
    label: str = ""
    keep: bool = False
    limits: Limits = field(default_factory=Limits)
    timeouts: GatewayTimeouts = field(default_factory=GatewayTimeouts)
    context: dict[str, Any] = field(default_factory=dict)  # who ran it: evolution run, round, role, candidate
    expert_until: int | None = None  # expert guidance recorded up to this ledger sequence number (None: all)
    local_selection: str = DEFAULT_LOCAL_SELECTION
    require_probes: bool = False
    min_probe_pass_rate: float | None = None
    target_probe_bar: float | None = None
    model_tools_enabled: bool = False
    model_acquire_enabled: bool = True
    model_pretrained_enabled: bool = False
    model_training_enabled: bool = True
    enabled_models: tuple[str, ...] = ()
    model_device: str = "auto"
    model_train_seconds: float = 300.0
    model_max_trains_per_gen: int = 4
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        from .models import parse_id_tuple, validate_model_tools_config

        object.__setattr__(self, "model_tools_enabled", bool(self.model_tools_enabled))
        object.__setattr__(self, "model_acquire_enabled", bool(self.model_acquire_enabled))
        object.__setattr__(self, "model_pretrained_enabled", bool(self.model_pretrained_enabled))
        object.__setattr__(self, "model_training_enabled", bool(self.model_training_enabled))
        object.__setattr__(self, "enabled_models", parse_id_tuple(self.enabled_models))
        device = str(self.model_device).strip().lower() if self.model_device is not None else ""
        object.__setattr__(self, "model_device", device)
        raw_effort = self.reasoning_effort
        if raw_effort is not None:
            if not isinstance(raw_effort, str):
                raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORTS)} or None")
            cleaned_effort = raw_effort.strip().lower()
            if not cleaned_effort:
                object.__setattr__(self, "reasoning_effort", None)
            elif cleaned_effort not in EFFORTS:
                raise ValueError(
                    f"invalid reasoning_effort {raw_effort!r}; must be one of {', '.join(EFFORTS)}"
                )
            else:
                object.__setattr__(self, "reasoning_effort", cleaned_effort)
        validate_model_tools_config(self)


class Events:
    """Ledger appends from any thread (one connection per append)."""

    def __init__(self, path: Path, run_id: str, kinds: frozenset[str] = EVENT_KINDS) -> None:
        self.path = path
        self.run_id = run_id
        self.kinds = kinds
        self._lock = threading.Lock()

    def __call__(self, kind: str, body: dict[str, Any]) -> None:
        if kind not in self.kinds:
            raise ValueError(f"unknown event {kind}")
        with self._lock, Ledger(self.path) as ledger:
            ledger.append(self.run_id, kind, body)


def _final_program(tools: EpisodeTools, root: Path, programs: Path, *,
                   allow_ratchet: bool = False,
                   harness_modules_dir: Path | None = None) -> dict[str, Any] | None:
    """The submission selected by the local policy, else an auto-ratcheted passing local eval (when
    ``allow_ratchet`` is set and the agent did not explicitly call ``keep_start()``), else the starting
    program; with no starting program, a snapshot of the current submission/ directory."""

    final = tools.final()
    if final is not None:
        return final
    if allow_ratchet and not getattr(tools, "kept_start", None):
        ratchet = tools.best_passing_eval()
        if ratchet is not None:
            return ratchet
    if tools.start is not None:
        return tools.start
    fallback = programs / "submissions" / "final-fallback" / "program"
    fallback.mkdir(parents=True, exist_ok=True)
    try:
        return {
            "n": None,
            "digest": snapshot(root / "work" / "submission", fallback, harness_modules_dir=harness_modules_dir),
            "program": str(fallback),
            "auto": True,
        }
    except ToolError:
        return None


def _rmtree_readonly_safe(root: Path) -> None:
    if not root.exists():
        return
    readonly_roots = (
        root / "work" / "notes" / "start_backup",
        root / "harness" / "modules",
        root / "work" / "submission" / RUNTIME_MODULES_PACKAGE,
    )
    for target in readonly_roots:
        if target.exists():
            for dirpath, _dirnames, filenames in os.walk(target, topdown=True):
                with contextlib.suppress(OSError):
                    os.chmod(dirpath, 0o700)
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    if not fpath.is_symlink():
                        with contextlib.suppress(OSError):
                            os.chmod(fpath, stat.S_IRUSR | stat.S_IWUSR)
    shutil.rmtree(root, ignore_errors=True)


def run_episode(config: EpisodeConfig, ledger_path: Path, *, bench: Bench | None = None,
                cancel: threading.Event | None = None, start_cache: StartCache | None = None,
                model_context: Any | None = None, service_gate: Any | None = None) -> dict[str, Any]:
    episode_id = f"ep:{uuid.uuid4().hex[:12]}"
    scratch = scratch_root()
    root = scratch / episode_id.replace(":", "-")
    try:
        # The agent can write anywhere in its episode directory. The judge and archive both use snapshots
        # from this sibling directory, which is outside the sandbox's allowed paths.
        with tempfile.TemporaryDirectory(prefix="episode-programs-", dir=scratch) as saved:
            return _run_episode(config, ledger_path, episode_id, root, Path(saved), bench=bench, cancel=cancel,
                                start_cache=start_cache, model_context=model_context, service_gate=service_gate)
    finally:
        if not config.keep:
            _rmtree_readonly_safe(root)


class _CombinedCancel:
    """Read-only cancel view triggered if either session teardown or run cancel fires."""

    __slots__ = ("_first", "_second")

    def __init__(self, first: threading.Event, second: threading.Event | None) -> None:
        self._first = first
        self._second = second

    def is_set(self) -> bool:
        return self._first.is_set() or (self._second is not None and self._second.is_set())


def _prepare_episode_model_context(
    config: EpisodeConfig,
    episode_id: str,
    base_context: Any | None,
    http_cancel: Any,
) -> Any | None:
    if not config.model_tools_enabled:
        return None
    from .models import ModelToolsContext, preflight_model_tools

    if base_context is not None and getattr(base_context, "enabled", False):
        ep_ctx = ModelToolsContext(
            config=base_context.config,
            allowed_models=base_context.allowed_models,
            broker=base_context.broker,
            cache=base_context.cache,
            artifacts=base_context.artifacts,
            run_id=base_context.run_id or episode_id,
            generation=base_context.generation,
            train_budget_remaining=base_context.train_budget_remaining,
            tool_call_seconds=base_context.tool_call_seconds,
            warmup_call_seconds=getattr(base_context, "warmup_call_seconds", None),
            allowed_train_tasks=getattr(base_context, "allowed_train_tasks", ()),
            forbidden_tasks=getattr(base_context, "forbidden_tasks", ()),
        )
        ep_ctx.ensure_broker(start_http=True, cancel=http_cancel)
        return ep_ctx
    preflight_model_tools(config)
    return ModelToolsContext.from_config(
        config,
        run_id=episode_id,
        start_broker=True,
        start_http=True,
        cancel=http_cancel,
    )


def _run_episode(config: EpisodeConfig, ledger_path: Path, episode_id: str, root: Path, programs: Path, *,
                 bench: Bench | None, cancel: threading.Event | None,
                 start_cache: StartCache | None = None,
                 model_context: Any | None = None,
                 service_gate: Any | None = None) -> dict[str, Any]:
    bench = bench or Bench.open(task_spec(config.task))
    runtime = discover_runtime()
    if runtime.dsh is None or runtime.node_root is None:
        raise FileNotFoundError("dsh not found; install DeepSeek Harness or set ECOGYM_DSH_BIN")
    harness = resolve(config.harness)
    harness_root = getattr(harness, "root", None)
    if not config.model_tools_enabled and isinstance(harness_root, Path) and harness_root.is_dir():
        from .models import scan_harness_model_tools

        scan = scan_harness_model_tools(harness_root)
        if scan.get("has_manifest") or scan.get("imports_ecogym_models"):
            raise ValueError(
                f"Mode A (model_tools_enabled=False) cannot run harness {config.harness!r} "
                "because it depends on ecogym_models / template/model_tools.json; "
                "enable --model-tools or choose a pure-Harness baseline"
            )
    agent = AgentSpec.of(harness.agent, config.model, config.reasoning_effort)
    trajectory = ecogym_home() / "trajectories" / root.name
    started = time.time()
    base_budget = config.minutes * 60
    timeouts = config.timeouts
    deadline = clock.now() + base_budget  # awake time: a sleeping machine spends none of the budget
    # fails (unknown route, missing key) before anything is created
    gateway = make_gateway(
        trajectory, tokens=config.tokens, deadline=deadline, model=agent.model, service_gate=service_gate
    )
    timeouts.apply(gateway, base_budget=base_budget, share=STALL_COMPENSATION_SHARE)
    gateway.tool_call_timeout_ms = max(
        2_400_000, int(config.limits.total_seconds * 1500), int(timeouts.stream_call_timeout * 1500)
    )
    for path in (root / "work" / "data", trajectory):
        path.mkdir(parents=True, exist_ok=True)
    events = Events(ledger_path, episode_id)
    harness.install(root)
    # Authoritative host-immutable modules directory outside episode_dir (unreachable by sandboxed agent).
    harness_root = getattr(harness, "root", None)
    host_modules_dir = (harness_root / "modules") if isinstance(harness_root, Path) else None
    harness_modules_dir = (
        host_modules_dir
        if (host_modules_dir is not None and not host_modules_dir.is_symlink() and host_modules_dir.is_dir())
        else None
    )
    harness_modules: tuple[Any, ...] = ()
    if harness_modules_dir is not None:
        harness_modules, _ = load_modules_isolated_from_dir(harness_modules_dir)
    else:
        with contextlib.suppress(ValueError, OSError):
            harness_modules = getattr(harness, "modules", ()) or ()
    http_cancel = threading.Event()
    if cancel is not None and cancel.is_set():
        http_cancel.set()
    ep_model_ctx = _prepare_episode_model_context(
        config, episode_id, model_context, _CombinedCancel(http_cancel, cancel)
    )
    try:
        model_extra = {"model_context": ep_model_ctx} if ep_model_ctx is not None else {}
        if ep_model_ctx is not None:
            from .models import canonical_model_tools_conditions, install_pyshim

            install_pyshim(root)
            model_tools_cond = canonical_model_tools_conditions(config)
        else:
            model_tools_cond = None
        start = starting_program(bench, root, runtime, config.limits, programs=programs, cache=start_cache,
                                 harness_modules_dir=harness_modules_dir, **model_extra)
        with Ledger(ledger_path) as ledger:
            advice = expert.guidance(ledger, bench.task, until=config.expert_until)
        visible = export_visible(
            bench, root / "work" / "data", expert=expert.render(advice) if advice else "",
            start_report=start["report"] if start else None,
            start_probes=start.get("probes") if isinstance(start, Mapping) else None,
            target_probe_bar=config.target_probe_bar,
            min_probe_pass_rate=config.min_probe_pass_rate,
            **model_extra,
        )
        deadline = clock.now() + base_budget  # the clock starts after starting program & visible data export finish
        gateway.deadline = deadline
        (root / "work" / "TASK.md").write_text(task_brief(bench, visible["boundaries"], minutes=config.minutes,
                                                          tokens=config.tokens, deadline=deadline, limits=config.limits,
                                                          selection_policy=config.local_selection,
                                                          start_local=start["local"]["score"] if start else None,
                                                          modules=harness_modules,
                                                          **model_extra),
                                               encoding="utf-8")
        (root / "work" / "notes").mkdir(exist_ok=True)
        if start is not None and start.get("program"):
            provision_start_backup(root / "work", Path(start["program"]))
        else:
            provision_start_backup(root / "work")
        max_ref_local = _max_local_reference_score(bench)
        deadline_fn = getattr(gateway, "effective_deadline", None)
        gw_gpu_dl_lock = threading.Lock()

        def _extend_gateway_deadline_for_gpu(delta_seconds: float) -> None:
            nonlocal deadline
            if not math.isfinite(delta_seconds) or delta_seconds <= 0.0:
                return
            with gw_gpu_dl_lock:
                deadline = float(deadline) + float(delta_seconds)
                cur_gw_dl = getattr(gateway, "deadline", None)
                if cur_gw_dl is not None and math.isfinite(float(cur_gw_dl)):
                    gateway.deadline = float(cur_gw_dl) + float(delta_seconds)

        tools_gpu_extra: dict[str, Any] = (
            {"gpu_tool_extension_cb": _extend_gateway_deadline_for_gpu}
            if ep_model_ctx is not None
            else {}
        )
        tools = EpisodeTools(bench=bench, root=root, runtime=runtime, limits=config.limits, deadline=deadline,
                             usage=gateway.usage, event=events, start=start, programs=programs,
                             selection_policy=config.local_selection, start_cache=start_cache,
                             budget_minutes=config.minutes, deadline_fn=deadline_fn,
                             grace_seconds=timeouts.wrap_up_grace,
                             require_probes=config.require_probes,
                             min_probe_pass_rate=config.min_probe_pass_rate,
                             target_probe_bar=config.target_probe_bar,
                             max_ref_local=max_ref_local,
                             harness_modules_dir=harness_modules_dir,
                             **model_extra,
                             **tools_gpu_extra)
        gateway.budget_hint_callback = _make_budget_hint_callback(
            tools,
            base_budget=base_budget,
            deadline_fn=deadline_fn,
            fallback_deadline=lambda: tools.deadline,
            gateway=gateway,
            max_ref_local=max_ref_local,
        )
        set_eval_cb = getattr(gateway, "set_eval_progress_callback", None)
        if callable(set_eval_cb):
            set_eval_cb(
                lambda: int(getattr(tools, "evaluations", 0) or 0) > 0,
                session_kind="episode",
            )

        logged = []
        protocol = judge_protocol_for(config.model_tools_enabled)

        def started_event(facts: dict[str, Any]) -> None:
            nonlocal deadline
            # Refresh deadline right before DSH launches so shims/dsh_version/setup never eat the agent's budget.
            now_start = clock.now()
            with gw_gpu_dl_lock:
                ext_so_far = float(getattr(tools, "gpu_tool_extended_seconds", 0.0) or 0.0)
                deadline = now_start + base_budget + ext_so_far
                gateway.deadline = deadline
                gateway._started_at = now_start
                tools.deadline = deadline
            logged.append(True)
            body: dict[str, Any] = {
                "task_id": bench.task.id, "label": config.label, "bench": bench.identity, "ecogym": __version__,
                "judge_protocol": protocol,
                "harness": {"digest": harness.digest, "name": harness.name, "parent": harness.parent},
                "model": agent.model, "agent": asdict(agent), "minutes": config.minutes, "tokens": config.tokens,
                "limits": asdict(config.limits), "timeouts": asdict(timeouts), "context": config.context,
                "root": str(root),
                "dsh": facts["dsh"], "sandbox": digest(facts["profile"].replace(str(root), "<episode>")
                                                       .replace(str(trajectory.resolve()), "<trajectory>")
                                                       .replace(str(trajectory), "<trajectory>")),
                "visible_rows": visible["rows"], "boundaries": visible["boundaries"], "expert_entries": len(advice),
                "expert_until": config.expert_until, "replace_margin": REPLACE_MARGIN,
                "local_selection": config.local_selection,
                "owner": {"pid": os.getpid(), "host": socket.gethostname()},
                "start": None if start is None else {"digest": start["digest"], "local": start["local"]},
            }
            if model_tools_cond is not None:
                body["model_tools"] = model_tools_cond
            events("episode_started", body)

        final = None
        selection_error = None
        pending_workspace: tuple[str, Path] | None = None
        workspace_submission_edited = False

        def close_tools() -> None:
            nonlocal final, selection_error, pending_workspace, workspace_submission_edited
            http_cancel.set()
            if ep_model_ctx is not None:
                with contextlib.suppress(Exception):
                    ep_model_ctx.release_http_session()
            tools.close()
            # Defer auto-ratchet until ``session.status`` / ``termination_reason`` is known so we never
            # override explicit ``keep_start()`` or clean finishes; snapshot no-start fallback and pending
            # workspace before the archive is written.
            try:
                final = _final_program(
                    tools, root, programs, allow_ratchet=False, harness_modules_dir=harness_modules_dir
                )
                if tools.final() is None:
                    ws_dir = programs / "timeout-workspace" / "program"
                    ws_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        ws_digest = snapshot(
                            root / "work" / "submission", ws_dir, harness_modules_dir=harness_modules_dir
                        )
                    except ToolError:
                        ws_digest = ""
                    if ws_digest:
                        start_dig = (tools.start or {}).get("digest") if isinstance(tools.start, dict) else None
                        start_prog_raw = (tools.start or {}).get("program") if isinstance(tools.start, dict) else None
                        start_prog_dir = Path(start_prog_raw) if start_prog_raw else None
                        if start_dig is None or (
                            ws_digest != start_dig and _is_substantive_workspace_edit(start_prog_dir, ws_dir)
                        ):
                            workspace_submission_edited = True
                    if ws_digest and not tools.has_evaluated_digest(ws_digest):
                        pending_workspace = (ws_digest, ws_dir)
            except Exception as error:
                selection_error = error

        def _provider_stalling() -> bool:
            slow_calls = int(getattr(gateway, "slow_call_count", 0) or 0)
            stall_wait = (
                float(getattr(gateway, "ttfb_excess_seconds", 0.0) or 0.0)
                + float(getattr(gateway, "stream_pause_seconds", 0.0) or 0.0)
            )
            return bool(
                gateway.failing
                or gateway.stalled_seconds() >= CONTINUE_PROVIDER_STALL_SHARE * base_budget
                or (
                    slow_calls >= SLOW_STARVE_MIN_CALLS
                    and stall_wait >= SLOW_STARVE_STALL_SHARE * max(60.0, base_budget)
                )
            )

        session: Session | None = None
        scored_report: Mapping[str, Any] | None = None
        finished_logged = False
        try:
            session = run_agent(
                root=root,
                prompt=_episode_prompt(
                    start,
                    model_context=ep_model_ctx,
                    free_evals=tools._ladder_free_evals(),
                    max_ref_local=max_ref_local,
                ),
                agent=agent,
                                tools=tools.catalog(),
                                gateway=gateway, deadline=deadline, trajectory=trajectory, runtime=runtime,
                                on_start=started_event, cancel=cancel,
                                follow_up=_follow_up(tools, deadline=deadline, minutes=config.minutes,
                                                     deadline_fn=deadline_fn,
                                                     provider_stalled_fn=_provider_stalling,
                                                     max_ref_local=max_ref_local,
                                                     sse_degenerate_fn=lambda: bool(
                                                         getattr(gateway, "last_chat_was_sse_degenerate", False)
                                                     ),
                                                     on_sse_recovery_reset=getattr(
                                                         gateway, "reset_sse_degenerate_state", None
                                                     )),
                                on_close=close_tools, programs=programs, **model_extra)
            if selection_error is not None:
                raise selection_error
            status = session.status
            budget = base_budget
            tool_loop_aborted_flag = bool(
                getattr(session, "tool_loop_aborted", False)
                or getattr(gateway, "tool_loop_aborted", False)
                or str(getattr(session, "status", "") or "").strip().lower() == "tool_loop_aborted"
                or str(getattr(session, "termination_reason", "") or "").strip().lower() == "tool_loop_aborted"
            )
            tool_loop_reason_str = str(
                getattr(session, "tool_loop_reason", "") or getattr(gateway, "tool_loop_reason", "") or ""
            )
            if tool_loop_aborted_flag and status not in ("infra_failed", "error", "crashed", "interrupted"):
                status = "tool_loop_aborted"
            eff_term_reason = (
                "tool_loop_aborted"
                if tool_loop_aborted_flag
                else str(getattr(session, "termination_reason", "") or status)
            )
            # Determine whether wall-timeout auto-ratchet should run BEFORE final starvation classification,
            # so winning workspace ratchets are never poisoned as provider_starved and failed n=24 ratchet
            # downgrades properly recompute starvation (strictly post-ratchet outcome.py SSoT!).
            extended_s = max(0.0, float(getattr(session, "extended_seconds", 0.0) or 0.0))
            hard_comp_s = _resolved_hard_stall_compensated(session, gateway=gateway, extended=extended_s)
            lost_s = max(
                float(getattr(session, "stalled_seconds", 0.0) or 0.0),
                float(getattr(session, "lost_seconds", 0.0) or 0.0),
            )
            uncomp_hard_s = max(0.0, lost_s - hard_comp_s)
            catastrophic_hard_stall = bool(status != "infra_failed" and uncomp_hard_s > STALL_SHARE * budget)
            term_reason = str(getattr(session, "termination_reason", "") or "").strip().lower()
            is_wall_timeout = (
                status == "timeout"
                and not catastrophic_hard_stall
                and not tool_loop_aborted_flag
                and not bool(getattr(session, "token_budget_refused", False))
                and term_reason in ("", "wall_timeout")
            )
            allow_auto_ratchet = bool(
                is_wall_timeout
                and tools.final() is None
                and getattr(tools, "kept_start", None) is None
            )
            ratchet_upgrade_outcome: str = "skipped"
            if allow_auto_ratchet:
                final = _final_program(
                    tools, root, programs, allow_ratchet=True, harness_modules_dir=harness_modules_dir
                )
                if (
                    final is not None
                    and final.get("auto_ratchet")
                    and not final.get("auto_workspace_ratchet")
                    and getattr(tools, "require_probes", False)
                ):
                    upgrade_fn = getattr(tools, "upgrade_ratchet_eval", None)
                    if callable(upgrade_fn):
                        upgrade_kw: dict[str, Any] = {"cancel": cancel}
                        if ep_model_ctx is not None:
                            try:
                                sig_params = inspect.signature(upgrade_fn).parameters
                                accepts_grace = "grace_seconds" in sig_params or any(
                                    p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                                )
                            except (TypeError, ValueError):
                                accepts_grace = False
                            if accepts_grace:
                                base_upgrade_grace = max(
                                    LOCAL_PROBE_MAX_SECONDS,
                                    float(getattr(tools, "grace_seconds", 0.0) or 0.0),
                                )
                                wall_ceiling = min(
                                    LOCAL_PROBE_MAX_TOTAL_SECONDS,
                                    max(LOCAL_PROBE_MAX_SECONDS, float(config.limits.total_seconds)),
                                )
                                upgrade_kw["grace_seconds"] = min(
                                    wall_ceiling,
                                    max(base_upgrade_grace, MODE_B_RATCHET_UPGRADE_GRACE_SECONDS),
                                )
                        upgrade_exc: Exception | None = None
                        try:
                            upgraded = upgrade_fn(final, **upgrade_kw)
                        except Cancelled:
                            raise
                        except Exception as exc:
                            upgraded = None
                            upgrade_exc = exc
                        recorded_outcome = str(getattr(tools, "last_ratchet_upgrade_outcome", "") or "").strip()
                        if upgraded is not None:
                            final = upgraded
                            ratchet_upgrade_outcome = recorded_outcome or "upgraded"
                        else:
                            if recorded_outcome:
                                ratchet_upgrade_outcome = recorded_outcome
                            elif isinstance(upgrade_exc, TimeoutError):
                                ratchet_upgrade_outcome = "timeout_reverted"
                            else:
                                ratchet_upgrade_outcome = "probe_failed_reverted"
                            final = _final_program(
                                tools, root, programs, allow_ratchet=False, harness_modules_dir=harness_modules_dir
                            )
            if allow_auto_ratchet and pending_workspace is not None:
                ws_digest, ws_dir = pending_workspace
                try:
                    ws_cand = tools.evaluate_ratchet_snapshot(ws_dir, ws_digest, cancel=cancel)
                except Cancelled:
                    raise
                except Exception:
                    ws_cand = None
                if ws_cand is not None:
                    prefer_ws = (
                        final is None
                        or final.get("start")
                        or final.get("auto")
                    )
                    if not prefer_ws:
                        select_fn = getattr(tools, "_select_best_passing", None)
                        if callable(select_fn):
                            try:
                                prefer_ws = (
                                    select_fn([final, ws_cand], prefer_last_single_window=False) is ws_cand
                                )
                            except TypeError:
                                prefer_ws = select_fn([final, ws_cand]) is ws_cand
                        else:
                            prefer_ws = tools._rank_key(ws_cand) > tools._rank_key(final)
                    if prefer_ws:
                        final = ws_cand

            # Strictly post-ratchet provider starvation & outcome.py SSoT classification!
            has_passing_final = bool(
                final is not None
                and not final.get("start")
                and not final.get("auto")
            )
            # Clean exit=0 episodes that explicitly called keep_start OR completed substantive work
            # (>=1 local eval + non-empty final report) and cleanly retained a valid start template
            # are valid completions and must NEVER be destroyed as infra_failed by _provider_starved.
            clean_exit_kept_start = bool(
                status == "finished"
                and getattr(session, "exit_code", None) in (0, None)
                and final is not None
                and bool(final.get("start"))
                and (
                    tools.kept_start is not None
                    or (
                        int(getattr(tools, "evaluations", 0) or 0) >= 1
                        and bool(str(getattr(session, "final_text", "") or "").strip())
                    )
                )
            )
            has_valid_completion = bool(has_passing_final or clean_exit_kept_start)
            auto_ratchet_final = bool(final.get("auto_ratchet")) if final is not None else False
            auto_ws_ratchet_final = bool(final.get("auto_workspace_ratchet")) if final is not None else False
            gw_telem = _gateway_telemetry(session, gateway)
            stalled_note = (
                _provider_starved(
                    session,
                    tools,
                    budget,
                    gateway=gateway,
                    workspace_edited=workspace_submission_edited,
                    has_passing_override=has_valid_completion,
                )
                if status != "infra_failed"
                else None
            )
            if stalled_note is not None:
                status = "infra_failed"  # the provider, not the harness: stalls invalidated this episode
            accepted_submissions = _accepted_submissions_count(tools)
            local_q_timeout_s = max(0.0, float(gw_telem.get("local_queue_timeout_seconds") or 0.0))
            provider_lost_s = max(
                float(session.stalled_seconds),
                lost_s - min(local_q_timeout_s, max(0.0, lost_s - float(session.stalled_seconds))),
            )
            sess_stderr_tail = str(getattr(session, "stderr_tail", "") or "")
            post_outcome_input: dict[str, Any] = {
                **session.to_dict(),
                **session_telemetry_dict(session),
                **gw_telem,
                "status": status,
                "termination_reason": eff_term_reason,
                "tool_loop_aborted": tool_loop_aborted_flag,
                "tool_loop_reason": tool_loop_reason_str,
                "ratchet_upgrade_outcome": ratchet_upgrade_outcome,
                "local_evaluations": tools.evaluations,
                "submissions": len(tools.submissions),
                "accepted_submissions": accepted_submissions,
                "auto_ratchet": auto_ratchet_final,
                "auto_workspace_ratchet": auto_ws_ratchet_final,
                "has_passing": has_valid_completion,
                "kept_start": bool(tools.kept_start is not None and not has_passing_final),
                "hard_stall_compensated_seconds": hard_comp_s,
                "lost_seconds": provider_lost_s,
                "budget_seconds": budget,
            }
            post_outcome = classify_episode_outcome(
                post_outcome_input,
                budget_seconds=budget,
                baseline_stream_tps=gw_telem.get("baseline_stream_tps"),
            )
            provider_starved_flag = (
                False
                if tool_loop_aborted_flag
                else bool(
                    stalled_note is not None
                    or post_outcome.provider_starved
                    or (
                        status == "infra_failed"
                        and not bool(getattr(session, "mcp_tools_missing", False))
                        and int(getattr(session, "answered_calls", 0) or 0) == 0
                    )
                )
            )
            stats_payload = {
                "provider_starved": provider_starved_flag,
                "tool_loop_aborted": tool_loop_aborted_flag,
                "tool_loop_reason": tool_loop_reason_str,
                "termination_reason": eff_term_reason,
                "ratchet_upgrade_outcome": ratchet_upgrade_outcome,
                "accepted_submissions": accepted_submissions,
                "slow_call_count": gw_telem["slow_call_count"],
                "excess_slow_wait_seconds": gw_telem["excess_slow_wait_seconds"],
                "uncompensated_excess_slow_wait_seconds": gw_telem["uncompensated_excess_slow_wait_seconds"],
                "llm_wait_seconds": gw_telem["llm_wait_seconds"],
                "active_stream_seconds": gw_telem["active_stream_seconds"],
                "qualifying_output_tokens": gw_telem["qualifying_output_tokens"],
                "hard_stall_compensated_seconds": gw_telem["hard_stall_compensated_seconds"],
                "slow_wait_compensated_seconds": gw_telem["slow_wait_compensated_seconds"],
                "ttfb_excess_seconds": gw_telem["ttfb_excess_seconds"],
                "stream_pause_seconds": gw_telem["stream_pause_seconds"],
                "throttle_excess_seconds": gw_telem["throttle_excess_seconds"],
                "throttle_compensated_seconds": gw_telem["throttle_compensated_seconds"],
                "throttle_cap_saturated": gw_telem["throttle_cap_saturated"],
                "local_queue_timeouts": gw_telem["local_queue_timeouts"],
                "local_queue_timeout_seconds": gw_telem["local_queue_timeout_seconds"],
                "budget_hints_emitted": gw_telem["budget_hints_emitted"],
                "zero_eval_checkpoints_emitted": gw_telem["zero_eval_checkpoints_emitted"],
                "token_budget_hints_emitted": gw_telem["token_budget_hints_emitted"],
                "pacing_hints_emitted": gw_telem["pacing_hints_emitted"],
                "noop_hints_emitted": gw_telem["noop_hints_emitted"],
                "noop_hard_errors_emitted": gw_telem["noop_hard_errors_emitted"],
                "sse_degenerate_aborts": gw_telem["sse_degenerate_aborts"],
                "main_sse_degenerate_aborts": gw_telem["main_sse_degenerate_aborts"],
                "sse_degenerate_retries": gw_telem["sse_degenerate_retries"],
                "sse_degenerate_graceful_stops": gw_telem["sse_degenerate_graceful_stops"],
                "last_chat_was_sse_degenerate": gw_telem["last_chat_was_sse_degenerate"],
                **(
                    {"baseline_stream_tps": gw_telem["baseline_stream_tps"]}
                    if "baseline_stream_tps" in gw_telem
                    else {}
                ),
                **(
                    {"recent_stream_tps": gw_telem["recent_stream_tps"]}
                    if "recent_stream_tps" in gw_telem
                    else {}
                ),
                **(
                    {"throughput_concurrency_tier": gw_telem["throughput_concurrency_tier"]}
                    if "throughput_concurrency_tier" in gw_telem
                    else {}
                ),
                **({"stderr_tail": sess_stderr_tail} if sess_stderr_tail else {}),
                **(
                    {"malformed_response_recoveries": int(getattr(session, "malformed_response_recoveries", 0) or 0)}
                    if int(getattr(session, "malformed_response_recoveries", 0) or 0) > 0
                    else {}
                ),
                **({"output_tokens": gw_telem["output_tokens"]} if "output_tokens" in gw_telem else {}),
                **(
                    {"streaming_tokens_per_sec": gw_telem["streaming_tokens_per_sec"]}
                    if "streaming_tokens_per_sec" in gw_telem
                    else {}
                ),
            }
            def _build_module_telemetry(selected: Mapping[str, Any] | None) -> dict[str, Any] | None:
                if not harness_modules:
                    return None
                telem_fn = getattr(tools, "module_telemetry", None)
                mod_telem: dict[str, Any] = (
                    dict(telem_fn()) if callable(telem_fn) else {"calls": {}, "errors": {}, "available": []}
                )
                mod_ids = [m.id for m in harness_modules]
                prog_raw = selected.get("program") if isinstance(selected, Mapping) else None
                pred_used = (
                    scan_predictor_module_usage(Path(prog_raw), mod_ids)
                    if isinstance(prog_raw, str) and prog_raw
                    else {}
                )
                mod_telem["predictor_modules_used"] = pred_used
                return mod_telem

            if status in _INFRA_INVALID_STATUSES:
                infra_dev, infra_devs = _collect_episode_model_devices(tools=tools)
                infra_mtool = _episode_model_tool_telemetry(tools=tools, report=None)
                infra_mod_telem = _build_module_telemetry(final)
                if status == "infra_failed":
                    if stalled_note is not None:
                        infra_term = (
                            "infra_degenerate_stream"
                            if stalled_note.startswith("provider SSE repetition abort")
                            else "infra_starved"
                        )
                    else:
                        infra_term = session.termination_reason or "infra_starved"
                else:
                    infra_term = eff_term_reason or status
                infra_stats = {
                    **stats_payload,
                    "termination_reason": infra_term,
                    "explicit_keep_start": bool(tools.kept_start is not None),
                    "scored_start": False,
                    "model_tool_device_used": infra_dev,
                    "model_tool_devices_used": infra_devs,
                    **infra_mtool,
                    **({"module_telemetry": infra_mod_telem} if infra_mod_telem is not None else {}),
                }
                # Do not burn hidden-stage judge CPU/GPU slots on infra-invalid episodes (infra_failed,
                # crashed, error, interrupted) that loop.py / outcome.py immediately discard and retry.
                finished = {
                    **session.to_dict(),
                    **session_telemetry_dict(session),
                    **gw_telem,
                    "status": status,
                    "termination_reason": infra_term,
                    "tool_loop_aborted": tool_loop_aborted_flag,
                    "tool_loop_reason": tool_loop_reason_str,
                    "ratchet_upgrade_outcome": ratchet_upgrade_outcome,
                    "local_evaluations": tools.evaluations,
                    "submissions": len(tools.submissions),
                    "accepted_submissions": accepted_submissions,
                    "notes": len(tools.notes), "questions": len(tools.questions),
                    "score": None, "local_check": LOCAL_STAGE,
                    "kept_start": False,
                    "explicit_keep_start": bool(tools.kept_start is not None),
                    "scored_start": False,
                    "rescue_triggered": tools.rescue_triggered, "hook_fired": tools.hook_fired,
                    "provider_starved": provider_starved_flag,
                    "stderr_tail": sess_stderr_tail,
                    "model_tool_device_used": infra_dev,
                    "model_tool_devices_used": infra_devs,
                    **infra_mtool,
                    **({"module_telemetry": infra_mod_telem} if infra_mod_telem is not None else {}),
                    "stats": infra_stats,
                }
                if stalled_note is not None:
                    finished["stalled"] = stalled_note
                events("episode_finished", finished)
                finished_logged = True
                return {"episode": episode_id, **finished, "scored": {}, "predictions": None}
            if final is not None:
                if not session.trajectory["files"].get("workspace.tar.gz"):
                    raise RuntimeError("the selected program could not be archived")
                report, evaluation = judge_steady(
                    bench, Path(final["program"]), SCORED_STAGE, runtime,
                    limits=config.limits, cancel=cancel, check_runtime_diagnostics=False, **model_extra,
                )
            else:
                evaluation = missing(bench.stage(SCORED_STAGE))
                report = report_of(bench, evaluation, None, protocol=protocol)
            scored_report = report
            report["references"] = reference_scores(bench, SCORED_STAGE)
            stored = save_predictions(trajectory / PREDICTIONS, bench, evaluation)
            scored = {
                key: report[key]
                for key in ("stage", "judge_protocol", "status", "origins", "score", "interval",
                            "coverage", "cells", "fit_seconds", "seconds", "errors", "references")
            }
            if ep_model_ctx is not None:
                for extra_key in (
                    "python_seconds",
                    "model_tool_seconds",
                    "warmup_wait_seconds",
                    "model_cache_hits",
                    "model_cache_misses",
                    "model_tool_error_count",
                    "model_tool_errors",
                    "last_model_tool_error",
                    "model_tool_device_used",
                    "model_tool_devices_used",
                ):
                    if extra_key in report:
                        scored[extra_key] = report[extra_key]
            elif report.get("model_tool_device_used") or report.get("model_tool_devices_used"):
                for extra_key in ("model_tool_device_used", "model_tool_devices_used"):
                    if extra_key in report:
                        scored[extra_key] = report[extra_key]
            if "rejudged" in report:  # the first judging ended as the machine's load can make it end (``judge_steady``)
                scored["rejudged"] = report["rejudged"]
            scored.update({"n": final.get("n") if final else None, "digest": final["digest"] if final else None,
                           "auto": bool(final.get("auto")) if final else False,
                           "auto_ratchet": bool(final.get("auto_ratchet")) if final else False,
                           "auto_workspace_ratchet": bool(final.get("auto_workspace_ratchet")) if final else False,
                           "start": bool(final.get("start")) if final else False, "predictions": PREDICTIONS,
                           "predictions_digest": file_digest(stored)})
            events("episode_scored", scored)
            ep_dev_used, ep_devs_used = _collect_episode_model_devices(report=report, tools=tools)
            ep_mtool = _episode_model_tool_telemetry(tools=tools, report=report)
            ep_mod_telem = _build_module_telemetry(final)
            scored_start_flag = bool(scored.get("start"))
            explicit_keep_start_flag = bool(tools.kept_start is not None and scored_start_flag)
            stats_payload["model_tool_device_used"] = ep_dev_used
            stats_payload["model_tool_devices_used"] = ep_devs_used
            stats_payload["explicit_keep_start"] = explicit_keep_start_flag
            stats_payload["scored_start"] = scored_start_flag
            stats_payload.update(ep_mtool)
            if ep_mod_telem is not None:
                stats_payload["module_telemetry"] = ep_mod_telem
            finished = {
                **session.to_dict(),
                **session_telemetry_dict(session),
                **gw_telem,
                "status": status,
                "termination_reason": eff_term_reason,
                "tool_loop_aborted": tool_loop_aborted_flag,
                "tool_loop_reason": tool_loop_reason_str,
                "ratchet_upgrade_outcome": ratchet_upgrade_outcome,
                "local_evaluations": tools.evaluations,
                "submissions": len(tools.submissions),
                "accepted_submissions": accepted_submissions,
                "notes": len(tools.notes), "questions": len(tools.questions),
                "score": scored["score"], "local_check": LOCAL_STAGE,
                "kept_start": explicit_keep_start_flag,
                "explicit_keep_start": explicit_keep_start_flag,
                "scored_start": scored_start_flag,
                "rescue_triggered": tools.rescue_triggered, "hook_fired": tools.hook_fired,
                "provider_starved": provider_starved_flag,
                "stderr_tail": sess_stderr_tail,
                "model_tool_device_used": ep_dev_used,
                "model_tool_devices_used": ep_devs_used,
                **ep_mtool,
                **({"module_telemetry": ep_mod_telem} if ep_mod_telem is not None else {}),
                "stats": dict(stats_payload),
            }
            events("episode_finished", finished)
            finished_logged = True
            return {"episode": episode_id, **finished, "scored": scored, "predictions": str(trajectory / PREDICTIONS)}
        except BaseException as error:  # agent, judge, or post-judge persistence stopped: emit episode_finished
            if logged and not finished_logged:
                status = "interrupted" if isinstance(error, (Cancelled, KeyboardInterrupt)) else "error"
                err_telem = _gateway_telemetry(session, gateway)
                err_session = getattr(error, "session", None)  # ``Cancelled`` and ``AgentCrashed`` carry the record
                if not isinstance(err_session, Session):
                    err_session = session
                base_telem = session_telemetry_dict(err_session) if isinstance(err_session, Session) else {
                    "tool_loop_aborted": bool(getattr(gateway, "tool_loop_aborted", False)),
                    "tool_loop_reason": str(getattr(gateway, "tool_loop_reason", "") or ""),
                }
                err_accepted = _accepted_submissions_count(tools)
                err_mtool = _episode_model_tool_telemetry(tools=tools, report=scored_report)
                err_stderr_tail = str(getattr(err_session, "stderr_tail", "") or "")
                if not err_stderr_tail and status == "error":
                    err_stderr_tail = _read_stderr_tail(
                        trajectory / "agent_stderr.txt",
                        root=root,
                        trajectory=trajectory,
                        redact_tokens=(gateway.token,),
                    )
                record = {
                    **base_telem,
                    "status": status,
                    "error": f"{type(error).__name__}: {error}"[:2000],
                    "stderr_tail": err_stderr_tail,
                    "seconds": round(time.time() - started, 1), "tokens": gateway.tokens,
                    "metered_tokens": gateway.metered, "llm_calls": gateway.calls,
                    "submissions": len(tools.submissions),
                    "accepted_submissions": err_accepted,
                    "unsettled": gateway.unsettled,
                    **err_telem,
                    **err_mtool,
                    "provider_starved": False,
                    "stats": {
                        "provider_starved": False,
                        "tool_loop_aborted": bool(base_telem.get("tool_loop_aborted", False)),
                        "tool_loop_reason": str(base_telem.get("tool_loop_reason") or ""),
                        "termination_reason": str(base_telem.get("termination_reason") or status),
                        "ratchet_upgrade_outcome": "skipped",
                        "accepted_submissions": err_accepted,
                        **({"stderr_tail": err_stderr_tail} if err_stderr_tail else {}),
                        **err_telem,
                        **err_mtool,
                    },
                    "trajectory": {"dir": str(trajectory)},
                }
                if isinstance(err_session, Session):
                    record.update({"exit_code": err_session.exit_code, "trajectory": err_session.trajectory})
                events("episode_finished", record)
                # the caller's record of this attempt names the episode, whose page says what went wrong
                with contextlib.suppress(AttributeError):
                    error.episode = episode_id
            raise
    finally:
        http_cancel.set()
        if ep_model_ctx is not None:
            with contextlib.suppress(Exception):
                ep_model_ctx.release_http_session()


__all__ = ["BUDGET_HINT_MIDPOINT_ZERO_EVAL_SHARE", "BUDGET_HINT_TOKEN_WARN_SHARE",
           "COMBINED_PROVIDER_LOSS_SHARE", "CRASHED_TRANSPORT_FAILED_CALLS",
           "EARLY_SSE_DEGENERATE_BUDGET_SHARE", "EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE",
           "EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS", "EVENT_KINDS", "NO_SUBMISSION_HARD_STALL_SHARE",
           "NO_SUBMISSION_OUTAGE_FAILED_CALLS", "NO_SUBMISSION_OUTAGE_LOST_SHARE",
           "NO_SUBMISSION_TIMEOUT_LOST_SHARE", "NO_SUBMISSION_TIMEOUT_STALL_SHARE",
           "PREDICTIONS", "PROMPT", "SESSION_TELEMETRY_KEYS", "SLOW_STARVE_BUDGET_SHARE",
           "SLOW_STARVE_LOW_PROGRESS_MIN_CALLS", "SLOW_STARVE_LOW_PROGRESS_SECONDS", "SLOW_STARVE_MIN_CALLS",
           "SLOW_STARVE_MIN_STREAM_WAIT_SECONDS", "SLOW_STARVE_MIN_THROUGHPUT_CALLS",
           "SLOW_STARVE_MIN_THROUGHPUT_TOK_PER_SEC", "SLOW_STARVE_STALL_LOW_PROGRESS_SECONDS",
           "SLOW_STARVE_STALL_SHARE", "SLOW_STARVE_UNCOMP_EXCESS_SHARE", "STALL_SHARE", "ZERO_PROGRESS_STALL_SHARE",
           "EpisodeConfig", "Events", "_gateway_telemetry", "_is_slow_stream_provider_starved", "_provider_starved",
           "run_episode"]
