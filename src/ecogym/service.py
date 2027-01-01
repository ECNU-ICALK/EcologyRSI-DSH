"""Thin HTTP service: a JSON API over the ledger.

The user interface is the DSH plugin in ``ecogym/web/plugin``: DSH starts this
service with ``--port 0 --exit-with-stdin`` and proxies ``/api/ecogym/*`` here
(the plugin answers ``_status`` and ``_restart`` itself). ``ROUTES`` lists every
endpoint with the ``Service`` method that answers it; ``GET /api/routes`` serves
the same table. The panel uses every group but the method arena, which is there
for programs using the service directly and for the tests (the command line runs
the arena itself). Every view
is folded from the ledger on request, so the service holds no state a restart
would lose beyond the runs it is executing.

The service binds to 127.0.0.1 by default. POSTs must carry ``X-Ecogym: 1``
(a custom header no cross-site form can send); with ``token`` set, every API
call needs ``Authorization: Bearer <token>``. ``close`` stops what the service
runs (agents and judges included), so evolution runs end as stopped and can be
resumed; a run still busy at its deadline is recorded as stopped by ``close``
itself. A run that says running belongs to the process named in its latest
round (``owner``); it is stale once that process is gone. ``auto_resume``
(started by ``ecogym serve``) resumes, every few minutes, the runs that asked
for it and stopped for a reason that passes: a shutdown of this service, an
outage of the model service that is over, or a process that died.
"""

from __future__ import annotations

import contextlib
import copy
import hmac
import inspect
import json
import logging
import math
import os
import re
import socket
import sqlite3
import statistics
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from importlib import util as importlib_util
from os import environ
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from . import __version__
from . import agents as _agents  # noqa: F401  (registers the llm proposer)
from .arena import Arena, RunConfig, RunStopped, fold, make_proposer, seal
from .arena.proposers import PROPOSERS
from .arena.sealed import exposure_key
from .data.catalog import cache_dir, dataset_dir, dataset_spec
from .data.loaders import source_files
from .data.spec import DatasetSpec
from .evaluation.harness import Bench
from .kernel.canonical import jsonable
from .kernel.ledger import Ledger, LedgerConflict
from .protocol.partitions import SEALED_STAGES, STAGES
from .report import render_run
from .solvers.base import solver_specs
from .task.spec import TaskSpec, task_spec, task_specs

MAX_BODY = 1_000_000
MODEL_CHECK_SECONDS = 600
MAX_TRACKED_ERRORS = 200
SSE_POLL_SECONDS = 1.0
SSE_KEEPALIVE_SECONDS = 15.0
HTML = "text/html; charset=utf-8"
SEALED_ORDER = tuple(stage for stage in STAGES if stage in SEALED_STAGES)
EXPORT_ID = re.compile(r"^\d{8}-\d{6}(?:-\d+)?$")
PREVIEW_MESSAGES = 16
PREVIEW_CHARS = 600
AUTO_RESUME_DELAY = 60.0  # seconds after the service starts before it first resumes runs by itself
AUTO_RESUME_EVERY = 300.0  # seconds between its looks at the ledger
AUTO_RESUME_LIMIT = 12  # automatic resumes of one run; after that it waits for a person
AUTO_RESUME_DEADLINE_MARGIN_SECONDS = 300.0  # skip auto-resume when deadline_unix is expired or too close
DEFAULT_MIN_ROLLOVER_VM_HOURS = 4.0  # minimum remaining VM hours required to spawn a same-VM rollover child
HOLDOUT_INCOMPLETE_UNBLOCK_ATTEMPTS = 3  # incomplete (non-quota) holdout attempts before unblocking rollover


def _parse_optional_env_float(name: str) -> float | None:
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_vm_lifetime_overrides(body: Mapping[str, Any] | None) -> dict[str, float]:
    """Extract validated explicit VM-lifetime override fields supplied in a request body."""

    if not isinstance(body, Mapping):
        return {}
    out: dict[str, float] = {}
    if body.get("vm_born_ts") not in (None, ""):
        born = _float(body["vm_born_ts"])
        if born <= 0.0:
            raise ValueError("vm_born_ts must be a positive Unix timestamp")
        out["vm_born_ts"] = born
    if body.get("vm_hard_cap_hours") not in (None, ""):
        cap_h = _float(body["vm_hard_cap_hours"])
        if cap_h < 0.0:
            raise ValueError("vm_hard_cap_hours must be non-negative")
        out["vm_hard_cap_hours"] = cap_h
    if body.get("min_rollover_vm_hours") not in (None, ""):
        min_h = _float(body["min_rollover_vm_hours"])
        if min_h < 0.0:
            raise ValueError("min_rollover_vm_hours must be non-negative")
        out["min_rollover_vm_hours"] = min_h
    return out


def _resolve_vm_lifetime(
    body: Mapping[str, Any] | None = None,
    *,
    vm_born_ts: float | None = None,
    vm_hard_cap_hours: float | None = None,
    min_rollover_vm_hours: float | None = None,
) -> tuple[float | None, float | None, float]:
    """Resolve ``(vm_safe_deadline, vm_born_ts, min_rollover_vm_hours)`` from kwargs > request body > env.

    Disabled (returns ``vm_safe_deadline=None``) outside Colab when ``vm_born_ts`` or ``vm_hard_cap_hours``
    is unset or ``<= 0``.
    """

    req = body if isinstance(body, Mapping) else {}
    born = vm_born_ts
    if born is None and req.get("vm_born_ts") not in (None, ""):
        born = _float(req["vm_born_ts"])
        if born <= 0.0:
            raise ValueError("vm_born_ts must be a positive Unix timestamp")
    if born is None:
        env_born = _parse_optional_env_float("ECOGYM_VM_BORN_TS")
        born = env_born if (env_born is not None and env_born > 0.0) else None

    cap_h = vm_hard_cap_hours
    if cap_h is None and req.get("vm_hard_cap_hours") not in (None, ""):
        cap_h = _float(req["vm_hard_cap_hours"])
        if cap_h < 0.0:
            raise ValueError("vm_hard_cap_hours must be non-negative")
    if cap_h is None:
        env_cap = _parse_optional_env_float("ECOGYM_VM_HARD_CAP_HOURS")
        cap_h = env_cap if (env_cap is not None and env_cap > 0.0) else None

    min_h = min_rollover_vm_hours
    if min_h is None and req.get("min_rollover_vm_hours") not in (None, ""):
        min_h = _float(req["min_rollover_vm_hours"])
        if min_h < 0.0:
            raise ValueError("min_rollover_vm_hours must be non-negative")
    if min_h is None:
        env_min = _parse_optional_env_float("ECOGYM_MIN_ROLLOVER_VM_HOURS")
        min_h = env_min if (env_min is not None and env_min >= 0.0) else DEFAULT_MIN_ROLLOVER_VM_HOURS

    if born is not None and born > 0.0 and cap_h is not None and cap_h > 0.0:
        return float(born) + float(cap_h) * 3600.0, float(born), float(min_h)
    return None, born, float(min_h)


def _flag(value: Any) -> bool:
    """A JSON boolean, or a form's text for one."""

    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")


def _int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("expected an integer, got boolean")
    return int(value)


def _float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("expected a number, got boolean")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("expected a finite number")
    return out


def _str_tuple(value: Any) -> tuple[str, ...]:
    from .evolution.loop import parse_model_ring

    return parse_model_ring(value)


def _id_tuple(value: Any) -> tuple[str, ...]:
    from .episodes.models import parse_id_tuple

    return parse_id_tuple(value)


_HARNESS_REF = re.compile(r"^(?:seed|[0-9a-f]{4,64})$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})

EVOLVE_FIELDS = {"harness": str, "generations": _int, "candidates": _int, "repeats": _int, "minutes": _float,
                 "tokens": _int, "model": str, "episode_reasoning_effort": str, "evolver_minutes": _float,
                 "evolver_tokens": _int, "evolver_model": str,
                 "evolver_models": _str_tuple, "concurrency": _int, "retries": _int, "outage_minutes": _float,
                 "auto_resume": _flag, "check_adoptions": _flag, "method_research": str, "local_selection": str,
                 "template_fast_track": _flag, "auto_fast_track": _flag, "early_prune": _flag,
                 "beam_width": _int, "reuse_incumbent": _flag, "gen0_auto_repeats": _flag,
                 "bootstrap_max_steps": _int,
                 "use_prior_runs": _flag, "relay_stages": _int, "relay_batch": _int, "relay_candidates": _int,
                 "model_tools_enabled": _flag, "model_acquire_enabled": _flag,
                 "model_pretrained_enabled": _flag, "model_training_enabled": _flag,
                 "enabled_models": _id_tuple, "model_device": str, "model_train_seconds": _float,
                 "model_max_trains_per_gen": _int,
                 "deadline_unix": _float, "holdout_verify_reserve_seconds": _float,
                 "auto_verify_on_finish": _flag,
                 "auto_rollover": _flag, "rollover_session_hours": _float,
                 "max_rollovers": _int, "parent_run_id": str, "rollover_index": _int}
DEFAULT_MODEL_ACQUIRE_ENABLED = True
DEFAULT_MODEL_PRETRAINED_ENABLED = False
DEFAULT_MODEL_TRAINING_ENABLED = True
LIMIT_FIELDS = {"fit_seconds": _float, "forecast_seconds": _float, "total_seconds": _float}
TIMEOUT_FIELDS = {"connect_timeout": _float, "upstream_timeout": _float, "stream_timeout": _float,
                  "call_timeout": _float, "stream_call_timeout": _float, "wrap_up_grace": _float,
                  "stall_compensation_seconds": _float}
HARNESS_TEXT = ("instructions.md", "memory/lessons.md", "harness.toml")
ARENA = "方法竞技"


@dataclass(frozen=True, slots=True)
class Route:
    """One endpoint under ``/api/``, answered by the ``Service`` method named ``handler``.

    ``{name}`` in ``path`` matches one segment. The handler gets the matched segments in order, then the
    POST's JSON object when ``body`` is set, then the ``query`` parameters as keywords (None when absent).
    ``html``: the handler returns a page instead of JSON. ``group`` and ``text`` describe it for people.
    """

    method: str
    path: str
    handler: str
    group: str
    text: str
    status: int = 200
    body: bool = False
    query: tuple[str, ...] = ()
    html: bool = False
    sse: bool = False

    def match(self, method: str, parts: list[str]) -> list[str] | None:
        """The path arguments when ``method`` and ``parts`` (the path's segments) are this route's, else None."""

        names = self.path.split("/")
        if method != self.method or len(names) != len(parts):
            return None
        found = []
        for name, part in zip(names, parts, strict=True):
            if name.startswith("{"):
                found.append(part)
            elif name != part:
                return None
        return found


ROUTES = (
    Route("GET", "catalog", "catalog", "目录", "任务、任务组、模型路由和进化的默认设置（面板打开时读一次）"),
    Route("GET", "routes", "routes", "目录", "这张接口表"),
    Route("GET", "events", "events_stream", "目录",
          "账本变更事件流（Server-Sent Events），可配合 ?since=seq 替代高频轮询",
          query=("since",), sse=True),
    Route("GET", "tasks/{task}/stages", "task_stages", "目录",
          "一个任务的时间分段：拟合、本地检验、隐藏期、封存时期"),
    Route("GET", "evolutions", "evolutions", "进化", "进化运行列表"),
    Route("POST", "evolutions", "start_evolution", "进化",
          "在后台开始一次进化（任务组、起点、代数、候选、回合、模型…）", status=201, body=True),
    Route("POST", "evolutions/reconcile-rollovers", "reconcile_rollovers_api", "进化",
          "检查持久化账本中因时间上限结束且需自动续跑的运行，幂等启动链式续跑会话", body=True),
    Route("GET", "evolutions/{run}", "evolution", "进化",
          "一次进化运行：各代、候选与比较、验证、训练任务的参考成绩、起点是哪些运行进化出来的、后端会不会自动继续它"),
    Route("GET", "evolutions/{run}/evolver/{generation}", "evolver_session", "进化",
          "一代的评审会话：看了哪些证据和版本、调了哪些工具、改了哪些文件，以及每一步（?steps=0 不带每一步，"
          "?stage=N 选接力阶段，?stage=bootstrap|bootstrap_N|bN、?bootstrap=1 或 generation=bootstrap|bN "
          "选模板引导步骤，?branch=B 选束进化分支）",
          query=("steps", "stage", "branch", "bootstrap")),
    Route("POST", "evolutions/{run}/stop", "stop", "进化", "这一代结束后停止"),
    Route("POST", "evolutions/{run}/abort", "abort", "进化", "立即中止：正在运行的智能体停下，继续时这一代重跑"),
    Route("POST", "evolutions/{run}/resume", "resume_evolution", "进化",
          "继续停下或中断的运行（{force: true}：仍像在另一个进程里运行时）", status=202, body=True),
    Route("POST", "evolutions/{run}/finish", "finish_evolution", "进化",
          "就此结束停下的运行：最后完成的一代之后的在任版本就是最终版本，之后可以验证，不能再继续", body=True),
    Route("POST", "evolutions/{run}/verify", "verify_evolution", "进化",
          "在后台验证：{kind: holdout, concurrency?, force?}、{kind: sealed, stage, allow_mixed_scope?}，或 "
          "{kind: adoptions}（还没复核的采纳，在训练任务的封存时期 validation 上复核）", status=202, body=True),
    Route("GET", "episodes", "episodes", "回合",
          "回合列表（支持 ?evolution=运行&generation=代&status=状态&limit=条数&offset=偏移&since_seq=游标）",
          query=("evolution", "status", "generation", "limit", "offset", "since_seq")),
    Route("GET", "episodes/{episode}", "episode", "回合",
          "一个回合：隐藏期成绩、本地检验与提交、笔记、最终回复、工具使用"),
    Route("GET", "episodes/{episode}/transcript", "episode_transcript", "回合",
          "一个回合的会话记录：智能体每一步的思考、工具调用和结果（回合结束后才有）"),
    Route("GET", "harnesses/{ref}", "harness", "Harness", "一个 Harness 版本：文件、指令、经验、DSH 设置"),
    Route("GET", "harnesses/{before}/diff/{after}", "harness_diff", "Harness", "两个版本逐文件的差异"),
    Route("POST", "models/check", "model_check", "模型", "{model}：现在能否调用（发一个很小的请求，结果缓存十分钟）",
          body=True),
    Route("POST", "models/benchmark", "model_benchmark", "模型",
          "{models, probes, concurrency}：串行与并发实测多路模型的流式工具调用稳定性与延迟", body=True),
    Route("GET", "models/tools", "model_tools", "模型",
          "探测预测模型工具运行时、后端算力设备与开源模型/训练器就绪状态"),
    Route("POST", "models/tools/check", "model_tool_check", "模型",
          "{model_id, device?}：检测单个预测模型工具或训练器能否运行（结果缓存十分钟）", body=True),
    Route("POST", "models/tools/release-idle", "release_idle_models", "模型",
          "当无活跃运行或验证任务时释放常驻模型推理工作进程，回收闲置 GPU 显存"),
    Route("GET", "models/artifacts", "model_artifacts", "模型",
          "已保存的不可变独立模型制品列表（无 pickle）"),
    Route("GET", "models/artifacts/{digest}", "model_artifact_detail", "模型",
          "单个独立模型制品的完整清单、训练任务、权重哈希与样本外指标"),
    Route("GET", "expert", "expert", "专家", "智能体提给专家的问题、回答和主动提示"),
    Route("POST", "expert/answer", "expert_answer", "专家", "回答一个问题 {question, text, by}", status=201, body=True),
    Route("POST", "expert/note", "expert_note", "专家", "写一条主动提示 {scope, text, by}", status=201, body=True),
    Route("GET", "exports", "exports", "训练数据", "账本旁的训练数据导出"),
    Route("POST", "exports", "start_export", "训练数据",
          "在后台导出 SFT 线程和偏好对 {min_score, include_failed, evolver, margin, cross_prompt}",
          status=202, body=True),
    Route("GET", "exports/{export}", "export_detail", "训练数据", "一次导出：清单、文件和第一条样本"),
    Route("GET", "runs", "runs", ARENA, "方法竞技的运行列表"),
    Route("POST", "runs", "start", ARENA, "在后台开始一次方法竞技", status=201, body=True),
    Route("GET", "runs/{run}", "run", ARENA, "一次方法竞技运行（结束后带各封存时期是否评过）"),
    Route("GET", "runs/{run}/cells", "cells", ARENA, "起点和最终方法的逐格成绩"),
    Route("GET", "runs/{run}/report", "report", ARENA, "静态 HTML 报告", html=True),
    Route("POST", "runs/{run}/stop", "stop", ARENA, "这一代结束后停止"),
    Route("POST", "runs/{run}/seal", "seal", ARENA, "封存评测 {stage: validation | final_test}", body=True),
)


def _domain_prefix(ref: str) -> str:
    """Extract the leading domain namespace from a task reference (``<domain>.<rest>[:<episode>]``)."""

    card = ref.split(":", 1)[0]
    return card.split(".", 1)[0]


def _suite_version(suite_id: str) -> tuple[str, int] | None:
    """Split ``<base>@<positive int>``; return None when ``suite_id`` has no numeric version suffix."""

    base, sep, raw = suite_id.rpartition("@")
    if sep and base and raw.isascii() and raw.isdigit():
        return base, int(raw)
    return None


_EPISODE_NORM = re.compile(r"[^a-z0-9]+")
_AUXILIARY_FILE_STEMS = frozenset({"weather", "gefs", "forecast", "forecasts", "nwp", "forcing", "meteo"})


def _norm_token(value: str) -> str:
    return _EPISODE_NORM.sub("_", value.strip().lower()).strip("_")


def _episode_matches(required: str, available_cf: set[str], available_norm: set[str]) -> bool:
    """True when ``required`` matches an available episode/directory name (exact, casefold, or prefixed suffix)."""

    req_cf = required.casefold()
    if req_cf in available_cf:
        return True
    req_norm = _norm_token(required)
    if not req_norm:
        return False
    if req_norm in available_norm:
        return True
    if "_" in req_norm:
        _, suffix = req_norm.split("_", 1)
        if suffix and suffix in available_norm:
            return True
    return False


def _raw_dataset_ready(spec: DatasetSpec, directory: Path, required_episodes: Sequence[str] = ()) -> bool:
    """Fast filesystem check that ``directory`` holds primary source files (and required episodes when applicable)."""

    if not directory.is_dir():
        return False
    try:
        files = source_files(spec, directory)
    except OSError:
        return False
    if not files:
        return False

    if "/" in spec.episodes:
        patterns = [spec.episodes]
        tail = spec.episodes.rsplit("/", 1)[-1]
        if not tail.endswith(".gz") and "*" not in tail:
            patterns.append(f"{spec.episodes}.gz")
        present_dirs: set[str] = set()
        try:
            for pattern in patterns:
                for match in directory.glob(pattern):
                    if match.is_file():
                        present_dirs.add(match.parent.name)
        except OSError:
            return False
        if not present_dirs:
            return False
        needed = [ep for ep in required_episodes if ep]
        if needed:
            avail_cf = {name.casefold() for name in present_dirs}
            avail_norm = {_norm_token(name) for name in present_dirs}
            return all(_episode_matches(ep, avail_cf, avail_norm) for ep in needed)
        return True

    root_patterns = [spec.episodes]
    if not spec.episodes.endswith(("*", ".gz")):
        root_patterns.append(f"{spec.episodes}.gz")
    try:
        if any(match.is_file() for pattern in root_patterns for match in directory.glob(pattern)):
            return True
    except OSError:
        return False

    # Panel dataset without root archive: accept per-episode subdirectories only when non-auxiliary target files
    # exist and cover every required episode.
    subdir_names: set[str] = set()
    for path in files:
        if path.parent != directory and path.parent.parent == directory:
            dir_low = path.parent.name.lower()
            if dir_low in _AUXILIARY_FILE_STEMS:
                continue
            base = path.name.lower().split(".", 1)[0]
            if base not in _AUXILIARY_FILE_STEMS and not any(
                base.startswith(f"{aux}_") or base.endswith(f"_{aux}") for aux in _AUXILIARY_FILE_STEMS
            ):
                subdir_names.add(path.parent.name)
    if not subdir_names:
        return False
    needed = [ep for ep in required_episodes if ep]
    if needed:
        avail_cf = {name.casefold() for name in subdir_names}
        avail_norm = {_norm_token(name) for name in subdir_names}
        return all(_episode_matches(ep, avail_cf, avail_norm) for ep in needed)
    return True


def _cached_dataset_ready(spec: DatasetSpec, required_episodes: Sequence[str] = ()) -> bool:
    """Check whether ``cache_dir()`` holds a cached ``.npz`` frame for ``spec`` covering ``required_episodes``."""

    try:
        cached_root = cache_dir()
        if not cached_root.is_dir():
            return False
        candidates = sorted(cached_root.glob(f"{spec.id}-*.npz"))
    except OSError:
        return False
    if not candidates:
        return False
    needed = [ep for ep in required_episodes if ep]
    if not needed:
        return True
    for path in candidates:
        try:
            with np.load(path, allow_pickle=False) as stored:
                if "episode_ids" not in stored.files:
                    continue
                avail = [str(ep) for ep in stored["episode_ids"]]
        except (OSError, ValueError, KeyError):
            continue
        avail_cf = {ep.casefold() for ep in avail}
        avail_norm = {_norm_token(ep) for ep in avail}
        if all(_episode_matches(ep, avail_cf, avail_norm) for ep in needed):
            return True
    return False


def _dataset_ready(
    dataset_id: str,
    ready_cache: dict[Any, bool] | None = None,
    *,
    required_episodes: Sequence[str] = (),
) -> bool:
    """Fast filesystem check for whether ``dataset_id`` is available locally without loading CSVs."""

    norm_eps = tuple(sorted({ep.casefold() for ep in required_episodes if ep}))
    cache_key: Any = (dataset_id, norm_eps) if norm_eps else dataset_id
    if ready_cache is not None and cache_key in ready_cache:
        return ready_cache[cache_key]
    ready = False
    try:
        spec = dataset_spec(dataset_id)
    except KeyError:
        spec = None
    if spec is not None:
        directory = dataset_dir(spec)
        if spec.bundled_dir is not None and directory == spec.bundled_dir and directory.is_dir():
            ready = True
        elif directory.is_dir():
            ready = _raw_dataset_ready(spec, directory, required_episodes)
        if not ready:
            ready = _cached_dataset_ready(spec, required_episodes)
    if ready_cache is not None:
        ready_cache[cache_key] = ready
    return ready


def _dataset_fetch_hint(dataset_id: str) -> str:
    """Build a domain-agnostic fetch command or data-root hint from ``DatasetSpec.path``."""

    try:
        spec = dataset_spec(dataset_id)
    except KeyError:
        return f"place {dataset_id} under $ECOGYM_DATA_ROOT (default ~/.ecogym/data)"
    domain = spec.path.split("/", 1)[0].strip()
    if domain and domain.isidentifier():
        try:
            if importlib_util.find_spec(f"ecogym.domains.{domain}.fetch") is not None:
                return f"python -m ecogym.domains.{domain}.fetch"
        except (ImportError, ValueError, ModuleNotFoundError):
            pass
    return f"place {dataset_id} under $ECOGYM_DATA_ROOT/{spec.path} (default ~/.ecogym/data/{spec.path})"


_HOLDOUT_OPEN_CACHE_LOCK = threading.Lock()
_HOLDOUT_OPEN_CACHE: dict[tuple[str, str, str, tuple[tuple[str, int, int], ...]], tuple[bool, str | None]] = {}
_LOG = logging.getLogger(__name__)


def _holdout_dataset_signature(spec: DatasetSpec, directory: Path) -> tuple[tuple[str, int, int], ...]:
    """Fast mtime+size signature of dataset files & cache archives so Bench.open() checks stay cached."""

    sig: list[tuple[str, int, int]] = []
    if directory.is_dir():
        with contextlib.suppress(OSError):
            for path in sorted(source_files(spec, directory))[:32]:
                with contextlib.suppress(OSError):
                    st = path.stat()
                    sig.append((path.name, int(st.st_mtime_ns), int(st.st_size)))
    with contextlib.suppress(OSError):
        cached_root = cache_dir()
        if cached_root.is_dir():
            for path in sorted(cached_root.glob(f"{spec.id}-*.npz"))[:8]:
                with contextlib.suppress(OSError):
                    st = path.stat()
                    sig.append((f"cache:{path.name}", int(st.st_mtime_ns), int(st.st_size)))
    return tuple(sig)


def _check_holdout_task_open(task_ref: str) -> tuple[bool, str | None]:
    """Validate that a holdout task can actually execute ``Bench.open()`` and materialize its stages.

    Cached by ``(task_id, data_dir, cache_dir, file_sig)`` so repeated readiness checks stay instantaneous
    while catching sparse/broken holdout partitions at startup rather than failing hours later.
    """

    try:
        spec = task_spec(task_ref)
        ds = dataset_spec(spec.dataset)
        directory = dataset_dir(ds)
        sig = _holdout_dataset_signature(ds, directory)
        cache_key = (spec.id, str(directory), str(cache_dir()), sig)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"[:300]

    with _HOLDOUT_OPEN_CACHE_LOCK:
        cached = _HOLDOUT_OPEN_CACHE.get(cache_key)
        if cached is not None:
            return cached

    from .episodes.workspace import LOCAL_STAGE, SCORED_STAGE

    try:
        bench = Bench.open(spec)
        for stage_name in (LOCAL_STAGE, SCORED_STAGE):
            bench.stage(stage_name)
        res: tuple[bool, str | None] = (True, None)
    except Exception as exc:
        res = (False, f"{type(exc).__name__}: {exc}"[:300])

    with _HOLDOUT_OPEN_CACHE_LOCK:
        if len(_HOLDOUT_OPEN_CACHE) >= 256:
            _HOLDOUT_OPEN_CACHE.clear()
        _HOLDOUT_OPEN_CACHE[cache_key] = res
    return res


def _suite_readiness(
    suite: Any,
    *,
    ready_cache: dict[Any, bool] | None = None,
    validate_holdout_open: bool = False,
) -> dict[str, Any]:
    """Check train and holdout/LODO dataset readiness for ``suite`` (and optionally smoke-open holdout tasks)."""

    train_refs = getattr(suite, "train", None)
    holdout_refs = getattr(suite, "holdout", None)
    train_by_ds: dict[str, list[str]] = {}
    holdout_by_ds: dict[str, list[str]] = {}

    if isinstance(train_refs, (list, tuple)):
        for ref in train_refs:
            with contextlib.suppress(KeyError):
                spec = task_spec(str(ref))
                train_by_ds.setdefault(spec.dataset, []).extend(spec.episodes)
    if isinstance(holdout_refs, (list, tuple)):
        for ref in holdout_refs:
            with contextlib.suppress(KeyError):
                spec = task_spec(str(ref))
                holdout_by_ds.setdefault(spec.dataset, []).extend(spec.episodes)

    train_missing = sorted(
        ds for ds, eps in train_by_ds.items()
        if not _dataset_ready(ds, ready_cache, required_episodes=eps)
    )
    holdout_missing = sorted(
        ds for ds, eps in holdout_by_ds.items()
        if not _dataset_ready(ds, ready_cache, required_episodes=eps)
    )
    holdout_open_errors: dict[str, str] = {}
    if validate_holdout_open and not holdout_missing and isinstance(holdout_refs, (list, tuple)):
        for ref in holdout_refs:
            ok, err = _check_holdout_task_open(str(ref))
            if not ok:
                holdout_open_errors[str(ref)] = err or "Bench.open failed"
    holdout_open_ready = not holdout_open_errors
    holdout_ready = (not holdout_missing) and holdout_open_ready
    missing = sorted(set(train_missing) | set(holdout_missing))
    return {
        "train_data_ready": not train_missing,
        "holdout_data_ready": holdout_ready,
        "holdout_open_ready": holdout_open_ready,
        "holdout_open_errors": holdout_open_errors,
        "data_ready": (not train_missing) and holdout_ready,
        "train_missing_datasets": train_missing,
        "holdout_missing_datasets": holdout_missing,
        "missing_datasets": missing,
    }


def _suite_entry(
    suite: Any,
    *,
    ready_cache: dict[Any, bool] | None = None,
    latest_versions: dict[str, int] | None = None,
) -> dict[str, Any]:
    from .evaluation.suite import signed_rank_critical

    # the one-sided signed-rank gate's critical count by candidates per round (Bonferroni): adopt when at most
    # this many Walsh averages of the task gains are <= 0 (the new-run form explains the gate with it)
    tasks = len(suite.train)
    critical = {str(k): signed_rank_critical(tasks, (1.0 - suite.gates.confidence) / k) for k in range(1, 7)} \
        if suite.gates.test == "signed_rank" and tasks >= 3 else None

    domains = sorted({_domain_prefix(ref) for ref in suite.train if ref})
    holdout_domains = sorted({_domain_prefix(ref) for ref in suite.holdout if ref})
    lodo_domains = sorted(set(holdout_domains) - set(domains))

    train_specs: list[TaskSpec] = []
    for ref in suite.train:
        with contextlib.suppress(KeyError):
            train_specs.append(task_spec(ref))

    known_future = any(bool(spec.known_future_roles) for spec in train_specs)
    has_probes = any(bool(spec.probes) for spec in train_specs)
    readiness = _suite_readiness(suite, ready_cache=ready_cache)

    steps_set: set[str] = set()
    horizons_set: set[int] = set()
    target_labels: list[str] = []
    seen_targets: set[str] = set()
    for spec in train_specs:
        horizons_set.update(int(h) for h in spec.horizons)
        try:
            ds = dataset_spec(spec.dataset)
            steps_set.add(ds.step)
            columns = {column.name: column for column in ds.columns}
        except KeyError:
            columns = {}
        for target in spec.targets:
            column = columns.get(target.name)
            label = (column.label if column is not None and column.label else target.name).strip()
            if label and label not in seen_targets:
                seen_targets.add(label)
                target_labels.append(label)

    parsed_ver = _suite_version(suite.id)
    superseded = bool(
        parsed_ver is not None
        and latest_versions is not None
        and latest_versions.get(parsed_ver[0], parsed_ver[1]) > parsed_ver[1]
    )
    is_legacy = bool((not known_future) or superseded)

    return {
        "id": suite.id,
        "title": suite.title,
        "train": list(suite.train),
        "holdout_tasks": len(suite.holdout),
        "gates": asdict(suite.gates),
        "notes": suite.notes.strip(),
        "repeats": suite.repeats,
        "recommended": suite.recommended,
        "signed_rank_critical": critical,
        "domains": domains,
        "holdout_domains": holdout_domains,
        "lodo_domains": lodo_domains,
        "is_multi_domain": len(domains) > 1,
        "known_future": known_future,
        "has_probes": has_probes,
        "data_ready": readiness["data_ready"],
        "train_data_ready": readiness["train_data_ready"],
        "holdout_data_ready": readiness["holdout_data_ready"],
        "missing_datasets": readiness["missing_datasets"],
        "train_missing_datasets": readiness["train_missing_datasets"],
        "holdout_missing_datasets": readiness["holdout_missing_datasets"],
        "steps": sorted(steps_set),
        "target_labels": target_labels,
        "horizons": sorted(horizons_set),
        "is_legacy": is_legacy,
    }


def _task_entry(task: TaskSpec, *, ready_cache: dict[Any, bool] | None = None) -> dict[str, Any]:
    """What the workbench needs to label a task's cells and explain its gates."""

    dataset = dataset_spec(task.dataset)
    columns = {column.name: column for column in dataset.columns}
    return {
        "id": task.id,
        "title": task.title,
        "dataset": task.dataset,
        "step": dataset.step,
        "cells": [cell.key for cell in task.cells],
        "targets": [{"name": target.name, "weight": target.weight, "label": columns[target.name].label,
                     "unit": columns[target.name].unit} for target in task.targets],
        "horizons": list(task.horizons),
        "gates": {"min_delta": task.gates.min_delta, "confidence": task.gates.confidence,
                  "cell_cap": task.gates.cell_cap, "cell_alpha": task.gates.cell_alpha},
        "presets": {name: body.get("note", "") for name, body in task.presets.items()},
        "episodes": list(task.episodes),
        "known_future": bool(task.known_future_roles),
        "has_probes": bool(task.probes),
        "data_ready": _dataset_ready(task.dataset, ready_cache, required_episodes=task.episodes),
    }


def _acquired_resources_payload() -> dict[str, Any]:
    """Read host-side ``AcquiredResourceRegistry`` for API/UI display (fail-safe empty payload)."""

    try:
        from .episodes.models.acquire import AcquiredResourceRegistry, acquired_models_root

        root = acquired_models_root()
        reg = AcquiredResourceRegistry(root)
        snap = reg.snapshot()
        return {
            "acquired_models_dir": str(root),
            "updated_at": str(snap.get("updated_at") or ""),
            "packages": reg.list_packages(),
            "models": reg.list_models(),
        }
    except Exception:
        return {
            "acquired_models_dir": "",
            "updated_at": "",
            "packages": [],
            "models": [],
        }


def _sse_update_payload(delta: Sequence[Any]) -> dict[str, Any]:
    """Compact SSE update payload summarizing a batch of new ledger events."""

    runs = list(dict.fromkeys(ev.run_id for ev in delta))
    kinds = list(dict.fromkeys(ev.kind for ev in delta))
    return {"seq": delta[-1].seq, "count": len(delta), "runs": runs[:50], "kinds": kinds[:20]}


def _chain_broken(ledger: Ledger, seq: int, expected_hash: str, tip_seq: int, tip_hash: str) -> bool:
    """True when the ledger truncated below ``seq`` or rewrote the event at ``seq`` (breaking the hash chain)."""

    if tip_seq < seq:
        return True
    if seq <= 0 or not expected_hash:
        return False
    if tip_seq == seq:
        return tip_hash != expected_hash
    return ledger.hash_at(seq) != expected_hash


class _LedgerBroadcaster:
    """Single shared ledger watcher fanning out updates to all open SSE subscribers via one Condition."""

    def __init__(self, ledger_path: Path, closing: threading.Event) -> None:
        self._path = ledger_path
        self._closing = closing
        self._cond = threading.Condition()
        self._subscribers = 0
        self._thread: threading.Thread | None = None
        self._seq = -1
        self._epoch = 0  # incremented whenever the ledger is truncated, rewritten, or replaced
        self._observed_seq = 0  # highest seq observed by any subscriber in the current epoch
        self._observed_hash = ""
        self._observed_file: tuple[str, int, int] | None = None
        self._last_batch: tuple[int, int, int, dict[str, Any]] | None = None  # (epoch, prev_seq, new_seq, payload)

    @property
    def epoch(self) -> int:
        with self._cond:
            return self._epoch

    def _start_watch_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._watch, name="ledger-sse-watch", daemon=True)
            self._thread.start()

    def _reset_idle_locked(self) -> None:
        self._thread = None
        self._seq = -1
        self._observed_seq = 0
        self._observed_hash = ""
        self._observed_file = None
        self._last_batch = None

    def subscribe(
        self,
        *,
        observed_epoch: int | None = None,
        observed_seq: int = 0,
        observed_hash: str = "",
        observed_file: tuple[str, int, int] | None = None,
    ) -> int:
        with self._cond:
            self._subscribers += 1
            if observed_epoch is None or observed_epoch == self._epoch:
                if observed_seq > self._observed_seq:
                    self._observed_seq = observed_seq
                    self._observed_hash = observed_hash
                    if observed_file is not None:
                        self._observed_file = observed_file
                elif observed_file is not None and self._observed_file is None:
                    self._observed_file = observed_file
            self._start_watch_locked()
            return self._seq

    def unsubscribe(self) -> None:
        with self._cond:
            self._subscribers = max(0, self._subscribers - 1)
            self._cond.notify_all()

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def wait_after(
        self, cursor: int, epoch: int, timeout: float
    ) -> tuple[int, int, dict[str, Any] | None, bool]:
        """Block until the ledger advances past ``cursor``, resets (epoch changes), ``timeout`` elapses, or closing."""

        with self._cond:
            if self._subscribers > 0 and not self._closing.is_set():
                self._start_watch_locked()
            if self._epoch == epoch and self._seq <= cursor and not self._closing.is_set():
                self._cond.wait(timeout=timeout)
            if self._epoch != epoch:
                return max(0, self._seq), self._epoch, None, True
            if self._seq <= cursor:
                return cursor, epoch, None, False
            batch = self._last_batch
            if batch is not None and batch[0] == epoch and batch[1] == cursor and batch[2] == self._seq:
                return self._seq, epoch, batch[3], False
            return self._seq, epoch, None, False

    def _record_reset(self, seq: int, tip_hash: str, file_key: tuple[str, int, int] | None) -> None:
        with self._cond:
            self._epoch += 1
            self._seq = seq
            self._observed_seq = seq
            self._observed_hash = tip_hash
            self._observed_file = file_key
            self._last_batch = None
            self._cond.notify_all()

    def _watch(self) -> None:
        ledger: Ledger | None = None
        opened_key: tuple[str, int, int] | None = None
        current = 0
        current_hash = ""
        try:
            while not self._closing.is_set():
                with self._cond:
                    if self._subscribers <= 0:
                        if self._thread is threading.current_thread():
                            self._reset_idle_locked()
                        return
                    obs_seq = self._observed_seq
                    obs_hash = self._observed_hash
                    obs_file = self._observed_file
                try:
                    if ledger is None:
                        ledger = Ledger(self._path)
                        opened_key = ledger._file_key()
                        current, current_hash = ledger.tip()
                        if (
                            (obs_file is not None and opened_key != obs_file)
                            or _chain_broken(ledger, obs_seq, obs_hash, current, current_hash)
                        ):
                            self._record_reset(current, current_hash, opened_key)
                        else:
                            with self._cond:
                                self._seq = max(self._seq, current)
                                if current >= self._observed_seq:
                                    self._observed_seq = current
                                    self._observed_hash = current_hash
                                    self._observed_file = opened_key
                                self._cond.notify_all()
                        continue
                    disk_key = ledger._file_key()
                    if disk_key is not None and disk_key != opened_key:
                        reopened = Ledger(self._path)
                        try:
                            new_key = reopened._file_key()
                            new_seq, new_hash = reopened.tip()
                        except Exception:
                            with contextlib.suppress(Exception):
                                reopened.close()
                            raise
                        old_ledger = ledger
                        ledger = reopened
                        opened_key = new_key
                        current, current_hash = new_seq, new_hash
                        with contextlib.suppress(Exception):
                            old_ledger.close()
                        self._record_reset(current, current_hash, opened_key)
                        continue
                    latest, latest_hash = ledger.tip()
                    if (
                        _chain_broken(ledger, current, current_hash, latest, latest_hash)
                        or _chain_broken(ledger, obs_seq, obs_hash, latest, latest_hash)
                    ):
                        current, current_hash = latest, latest_hash
                        self._record_reset(latest, latest_hash, opened_key)
                        continue
                    if latest > current:
                        delta = ledger.events_since(current)
                        if delta:
                            end_seq = delta[-1].seq
                            end_hash = delta[-1].hash
                            payload = _sse_update_payload(delta)
                            with self._cond:
                                self._last_batch = (self._epoch, current, end_seq, payload)
                                self._seq = max(self._seq, end_seq)
                                if end_seq >= self._observed_seq:
                                    self._observed_seq = end_seq
                                    self._observed_hash = end_hash
                                    self._observed_file = opened_key
                                self._cond.notify_all()
                            current, current_hash = end_seq, end_hash
                            continue
                except (sqlite3.Error, OSError):
                    pass
                self._closing.wait(SSE_POLL_SECONDS)
        except Exception:
            pass
        finally:
            if ledger is not None:
                with contextlib.suppress(Exception):
                    ledger.close()
            with self._cond:
                if self._thread is threading.current_thread():
                    if self._subscribers <= 0:
                        self._reset_idle_locked()
                    else:
                        self._thread = None
                self._cond.notify_all()


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class Service:
    def __init__(self, ledger_path: Path, *, token: str | None = None) -> None:
        self.ledger_path = Path(ledger_path)
        self.token = token
        self._benches: dict[str, Bench] = {}
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()  # guards _errors, _resume_notes, _model_checks
        self._rollover_lock = threading.Lock()  # serializes idempotent auto-rollover checks & launches
        self._jobs = threading.RLock()  # held from "is it running?" until the new thread is registered
        self._starting: set[str] = set()  # in-flight start_evolution probes (outside _jobs)
        self._starting_done = threading.Condition(self._jobs)
        self._stops: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._errors: dict[str, str] = {}  # failures raised before a run could log anything
        self._verifying: dict[str, threading.Thread] = {}
        self._evolutions: dict[str, Any] = {}  # run id -> Evolution, for abort and shutdown
        self._cancels: dict[str, threading.Event] = {}  # holdout verifications
        self._exporting: dict[str, threading.Thread] = {}
        self._rollover_threads: set[threading.Thread] = set()  # in-flight post-finish rollover hooks
        self._rolling_over: dict[str, threading.Thread] = {}  # run_id -> active rollover handoff thread
        self._rollover_deferred: dict[str, dict[str, Any]] = {}  # run_id -> same-VM deferral metadata
        self._vm_lifetime_overrides: dict[str, dict[str, float]] = {}  # run_id -> explicit request VM cap overrides
        self._model_checks: dict[str, tuple[float, dict[str, Any]]] = {}
        self._model_tool_checks: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._closing = threading.Event()  # set by close: background loops end
        self._resume_notes: dict[str, dict[str, Any]] = {}  # run id -> what the last automatic-resume look found
        # Incremental (file, seq, hash)-verified read model cache: avoids O(N) refolding on polls while
        # invalidating cleanly on ledger file replacement, truncation, or in-place rewrite.
        self._cache_lock = threading.Lock()
        self._cache_seq: int = -1
        self._cache_hash: str = ""
        self._cache_file: tuple[str, int, int] | None = None
        self._cache_gen: int = 0
        self._evo_order: list[str] = []
        self._evo_views: dict[str, dict[str, Any]] = {}
        self._evo_spent: dict[str, dict[str, Any]] = {}
        self._evo_ancestry: dict[str, list[dict[str, Any]]] = {}
        self._ep_order: list[str] = []
        self._ep_summaries: dict[str, dict[str, Any]] = {}
        self._ep_refs: dict[str, dict[str, Any]] = {}
        self._ep_last_seq: dict[str, int] = {}
        self._ep_by_evo: dict[str, list[str]] = {}
        self._broadcaster = _LedgerBroadcaster(self.ledger_path, self._closing)
        self.auto_resuming = False  # whether auto_resume runs in this service
        self.started = datetime.now(UTC)
        Ledger(self.ledger_path).close()  # create the file and schema up front

    def _prune_runtime_state(self) -> None:
        """Trim finished thread references and expired diagnostic maps so long-lived daemons stay bounded."""

        now = time.monotonic()
        with self._jobs:
            for key in [k for k, thread in self._verifying.items() if not thread.is_alive()]:
                self._verifying.pop(key, None)
                self._cancels.pop(key, None)
            for key in [k for k, thread in self._exporting.items() if not thread.is_alive()]:
                self._exporting.pop(key, None)
            for key in [k for k, thread in self._threads.items()
                        if not thread.is_alive() and k not in self._evolutions]:
                self._threads.pop(key, None)
                self._stops.pop(key, None)
        with self._state_lock:
            for key in [k for k, (stamp, _) in list(self._model_checks.items()) if now - stamp >= MODEL_CHECK_SECONDS]:
                self._model_checks.pop(key, None)
            for key in [k for k, (stamp, _) in list(self._model_tool_checks.items())
                        if now - stamp >= MODEL_CHECK_SECONDS]:
                self._model_tool_checks.pop(key, None)
            for store in (self._errors, self._resume_notes, self._rollover_deferred):
                while len(store) > MAX_TRACKED_ERRORS:
                    store.pop(next(iter(store)), None)

    def _sync_read_model(self, ledger: Ledger) -> int:
        """Keep evolution views, spending, and episode summaries synchronized with ``ledger.last_seq()``."""

        from .episodes.history import START as EP_START
        from .episodes.history import fold_episode
        from .episodes.history import summary as episode_summary
        from .evolution import fold as fold_evo
        from .evolution.fold import START as EVO_START
        from .evolution.fold import spending

        def _index_episode(rid: str, evs: Sequence[Any], *, is_new: bool) -> str | None:
            record = fold_episode(evs)
            if is_new:
                self._ep_order.append(rid)
            self._ep_summaries[rid] = episode_summary(record)
            refs = (record.get("scored") or {}).get("references")
            if refs:
                self._ep_refs[rid] = refs
            self._ep_last_seq[rid] = evs[-1].seq
            evo_id = (record.get("context") or {}).get("evolution")
            if evo_id:
                evo_key = str(evo_id)
                if is_new:
                    self._ep_by_evo.setdefault(evo_key, []).append(rid)
                return evo_key
            return None

        with self._cache_lock:
            file_key = ledger._file_key()
            current, tip_hash = ledger.tip()
            same_file = file_key == self._cache_file
            if same_file and current == self._cache_seq and tip_hash == self._cache_hash:
                return current
            if (
                self._cache_seq < 0
                or not same_file
                or _chain_broken(ledger, self._cache_seq, self._cache_hash, current, tip_hash)
            ):
                evo_ids = ledger.runs(first=EVO_START)
                evo_grouped = ledger.events_by_runs(evo_ids)
                self._evo_order = list(evo_ids)
                self._evo_views = {rid: fold_evo(evo_grouped[rid]) for rid in evo_ids if evo_grouped.get(rid)}
                self._evo_spent = spending(ledger, self._evo_views) if self._evo_views else {}
                self._evo_ancestry = {}

                ep_ids = ledger.runs(first=EP_START)
                ep_grouped = ledger.events_by_runs(ep_ids)
                self._ep_order = []
                self._ep_summaries = {}
                self._ep_refs = {}
                self._ep_last_seq = {}
                self._ep_by_evo = {}
                for rid in ep_ids:
                    evs = ep_grouped.get(rid)
                    if evs:
                        _index_episode(rid, evs, is_new=True)
                self._cache_seq = current
                self._cache_hash = tip_hash
                self._cache_file = file_key
                self._cache_gen += 1
                return current

            delta = ledger.events_since(self._cache_seq)
            if not delta:
                self._cache_seq = current
                self._cache_hash = tip_hash
                self._cache_file = file_key
                return current
            touched = list(dict.fromkeys(event.run_id for event in delta))
            grouped = ledger.events_by_runs(touched)
            touched_evos: set[str] = set()
            evo_changed = False
            for rid in touched:
                evs = grouped.get(rid)
                if not evs:
                    continue
                first_kind = evs[0].kind
                if first_kind == EVO_START:
                    if rid not in self._evo_views:
                        self._evo_order.append(rid)
                    self._evo_views[rid] = fold_evo(evs)
                    touched_evos.add(rid)
                    evo_changed = True
                elif first_kind == EP_START:
                    evo_key = _index_episode(rid, evs, is_new=rid not in self._ep_summaries)
                    if evo_key and evo_key in self._evo_views:
                        touched_evos.add(evo_key)
            if evo_changed:
                self._evo_ancestry.clear()  # adoption/verification in any run can update ancestry chains
            if touched_evos:
                subset = {rid: self._evo_views[rid] for rid in touched_evos if rid in self._evo_views}
                if subset:
                    self._evo_spent.update(spending(ledger, subset))
            self._cache_seq = delta[-1].seq
            self._cache_hash = delta[-1].hash
            self._cache_file = file_key
            self._cache_gen += 1
            return self._cache_seq

    def warm(self) -> None:
        """Import the evolution and episode code ahead of the first request (it takes seconds when cold)."""

        try:
            self.catalog()
            self.evolutions()
            self.episodes()
        except Exception:  # only a head start; the request will report any real problem
            pass

    def bench(self, task_id: str) -> Bench:
        with self._lock:
            if task_id not in self._benches:
                self._benches[task_id] = Bench.open(task_id)
            return self._benches[task_id]

    def catalog(self) -> dict[str, Any]:
        from .episodes import providers
        from .episodes.models import probe_capabilities
        from .evolution import EvolveConfig
        from .evolution.methods import MethodRegistry
        from .evolution.relay import MIN_STAGE_MINUTES
        from .harness import HarnessError, resolve
        from .task.suite import suite_specs

        defaults = asdict(EvolveConfig(suite=""))
        defaults["model_acquire_enabled"] = DEFAULT_MODEL_ACQUIRE_ENABLED
        defaults["model_pretrained_enabled"] = DEFAULT_MODEL_PRETRAINED_ENABLED
        defaults["model_training_enabled"] = DEFAULT_MODEL_TRAINING_ENABLED
        try:
            harness_model = resolve("seed").agent.model
        except (HarnessError, OSError, ValueError):
            harness_model = None
        registry = environ.get("ECOGYM_METHOD_REGISTRY")
        registry_available = False
        if registry:
            with contextlib.suppress(OSError, ValueError):  # launching a run reports configuration errors
                registry_available = MethodRegistry(Path(registry)).available()
        all_tasks = task_specs()
        all_suites = suite_specs()
        ready_cache: dict[Any, bool] = {}
        latest_versions: dict[str, int] = {}
        for suite in all_suites:
            parsed = _suite_version(suite.id)
            if parsed is not None:
                base, ver = parsed
                if ver > latest_versions.get(base, -1):
                    latest_versions[base] = ver
        return {
            "version": __version__,
            "ledger": str(self.ledger_path),
            "harness_model": harness_model,
            "models": providers.describe(),  # model routes for the pickers: DeepSeek and DSH's providers
            "model_tools": {**probe_capabilities(), "acquired_resources": _acquired_resources_payload()},
            "tasks": [_task_entry(task, ready_cache=ready_cache) for task in all_tasks],
            "suites": [
                _suite_entry(suite, ready_cache=ready_cache, latest_versions=latest_versions)
                for suite in all_suites
            ],
            "evolve_defaults": {
                **{key: defaults[key] for key in EVOLVE_FIELDS},
                **{key: defaults["limits"][key] for key in LIMIT_FIELDS},
                **{key: defaults["timeouts"][key] for key in TIMEOUT_FIELDS},
            },
            "min_stage_minutes": MIN_STAGE_MINUTES,
            "method_registry_available": registry_available,
            "datasets": sorted({task.dataset for task in all_tasks}),
            "solvers": [s.describe() for s in solver_specs()],
            "proposers": sorted(PROPOSERS),
        }

    def routes(self) -> list[dict[str, Any]]:
        return [{"method": route.method, "path": f"/api/{route.path}", "group": route.group, "text": route.text}
                for route in ROUTES]

    def task_stages(self, task_id: str) -> dict[str, Any]:
        """One task's time line: every stage's interval in days from the task's first row (no values)."""

        from .data.spec import steps_per_day
        from .episodes.judge import episode_of, iso

        bench = self.bench(task_id)
        episode, step = episode_of(bench), bench.frame.step
        per_day = steps_per_day(step)
        times = bench.frame.time[bench.frame.episode_rows(episode)]
        first, last = int(times[0]), int(times[-1]) + 1
        stages = []
        for stage in STAGES:
            start, end = bench.partitions.intervals[stage][episode]
            begin, until = iso(np.array([start, end]), step)
            stages.append({"stage": stage, "start": begin, "end": until,
                           "from_days": round((start - first) / per_day, 2), "days": round((end - start) / per_day, 2)})
        begin, until = iso(np.array([first, last]), step)
        return {"task": task_id, "step": step, "start": begin, "end": until,
                "days": round((last - first) / per_day, 2), "stages": stages}

    # ---- harness evolution, episodes, experts ---------------------------------------------------------------

    def _view_is_quota_exhausted(
        self, view: Mapping[str, Any], *, recorded_error: str | None = None
    ) -> bool:
        from .episodes.providers import is_quota_exhausted_error

        waiting = view.get("waiting")
        if isinstance(waiting, Mapping) and (
            bool(waiting.get("quota_exhausted"))
            or is_quota_exhausted_error(None, str(waiting.get("error") or waiting.get("probe") or ""))
        ):
            return True
        if view.get("status") in ("failed", "stopped") and (
            bool(view.get("quota_exhausted"))
            or is_quota_exhausted_error(None, str(view.get("error") or ""))
        ):
            return True
        ver = view.get("verification") if isinstance(view.get("verification"), Mapping) else {}
        held = ver.get("holdout")
        if isinstance(held, Mapping) and held.get("complete") is False and (
            bool(held.get("quota_exhausted"))
            or str(held.get("aborted_reason") or "") == "quota_exhausted"
            or is_quota_exhausted_error(None, str(held.get("quota_error") or ""))
        ):
            return True
        return bool(recorded_error and is_quota_exhausted_error(None, str(recorded_error)))

    def _rollover_deferred_state(
        self,
        run_id: str,
        view: Mapping[str, Any],
        *,
        all_views: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if view.get("rollover_child_run_id"):
            with self._state_lock:
                self._rollover_deferred.pop(run_id, None)
            return None
        with self._state_lock:
            recorded = dict(self._rollover_deferred[run_id]) if run_id in self._rollover_deferred else None
            vm_override = dict(self._vm_lifetime_overrides.get(run_id) or {})
        if recorded is not None:
            return recorded
        vm_safe_deadline, _vm_born, min_vm_hours = _resolve_vm_lifetime(vm_override or None)
        if vm_safe_deadline is None:
            return None
        vm_remaining_s = vm_safe_deadline - time.time()
        if vm_remaining_s >= min_vm_hours * 3600.0:
            return None
        if self.rollover_eligible(view, all_views=all_views) is not None:
            return {
                "deferred": True,
                "reason": "insufficient_vm_lifetime",
                "vm_remaining_hours": round(max(0.0, vm_remaining_s) / 3600.0, 3),
                "min_rollover_vm_hours": round(min_vm_hours, 3),
                "vm_safe_deadline": round(vm_safe_deadline, 3),
            }
        return None

    def _incomplete_holdout_attempts(self, ledger: Ledger, run_id: str) -> int:
        count = 0
        for ev in ledger.events(run_id, "holdout_verified"):
            if ev.body.get("complete") is False and not ev.body.get("quota_exhausted"):
                count += 1
        return count

    def evolutions(self) -> list[dict[str, Any]]:
        from .evolution import summary

        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
        with self._cache_lock:
            order = list(self._evo_order)
            views = {rid: self._evo_views[rid] for rid in order if rid in self._evo_views}
            spent = {rid: self._evo_spent.get(rid) for rid in order}
        with self._state_lock:
            errors_snapshot = list(self._errors.items())
        errors_by_run = dict(errors_snapshot)
        children_by_parent = self._rollover_children_by_parent(views)
        runs = []
        for rid in order:
            view = views.get(rid)
            if view is None:
                continue
            item = summary(view, spent.get(rid))
            if not item.get("rollover_child_run_id") and rid in children_by_parent:
                item["rollover_child_run_id"] = children_by_parent[rid]
            view_with_child = (
                {**view, "rollover_child_run_id": item["rollover_child_run_id"]}
                if item.get("rollover_child_run_id") and not view.get("rollover_child_run_id")
                else view
            )
            item["active"] = self._alive(item["run_id"], include_rollover=True)
            item["rolling_over"] = self._is_rolling_over(item["run_id"])
            item["verifying"] = self._alive(item["run_id"], verifying=True)
            item["stale"] = not item["active"] and self._stale(view)
            recorded_error = errors_by_run.get(item["run_id"])
            if recorded_error and not item.get("error"):
                item["error"] = str(recorded_error)[:300]
            rollover_err = errors_by_run.get(f"rollover:{rid}")
            item["rollover_error"] = str(rollover_err)[:300] if rollover_err else None
            deferred_info = self._rollover_deferred_state(rid, view_with_child, all_views=views)
            item["rollover_deferred"] = bool(deferred_info)
            if deferred_info is not None:
                item["rollover_deferred_reason"] = deferred_info.get("reason")
                item["rollover_deferred_vm_remaining_hours"] = deferred_info.get("vm_remaining_hours")
            item["resumable"] = self.resumable(view_with_child)
            item["quota_exhausted"] = self._view_is_quota_exhausted(
                view_with_child, recorded_error=recorded_error
            )
            runs.append(item)
        known = {item["run_id"] for item in runs}
        for run_id, error in errors_snapshot:
            if run_id.startswith("evo:") and run_id not in known:
                runs.append({"run_id": run_id, "status": "failed", "error": error, "active": False})
        return list(reversed(runs))

    def _is_rolling_over(self, run_id: str) -> bool:
        with self._jobs:
            thread = self._rolling_over.get(run_id)
            return thread is not None and thread.is_alive()

    def _alive(self, run_id: str, *, verifying: bool = False, include_rollover: bool = False) -> bool:
        with self._jobs:
            thread = (self._verifying if verifying else self._threads).get(run_id)
            if thread is not None and thread.is_alive():
                return True
            if include_rollover and not verifying:
                r_thread = self._rolling_over.get(run_id)
                return r_thread is not None and r_thread.is_alive()
            return False

    def _stale(self, view: dict[str, Any]) -> bool:
        """Says running, but no thread of this service runs it and its owner process is gone (``loop.stale``);
        callers check this service's own threads first."""

        from .evolution.loop import stale

        return stale(view)

    def evolution(self, run_id: str) -> dict[str, Any]:
        from .evolution.ancestry import ancestry
        from .evolution.loop import spent_by

        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
            with self._cache_lock:
                cached = self._evo_views.get(run_id)
                if cached is None:
                    raise ApiError(HTTPStatus.NOT_FOUND, f"no evolution run {run_id}")
                view = copy.deepcopy(cached)
                if not view.get("rollover_child_run_id"):
                    linked_child = self._rollover_children_by_parent(self._evo_views).get(run_id)
                    if linked_child:
                        view["rollover_child_run_id"] = linked_child
                spent = copy.deepcopy(self._evo_spent.get(run_id))
                ep_refs = dict(self._ep_refs)
                ep_meta: dict[str, tuple[Any, Any]] = {}
                for round_ in view["rounds"]:
                    for stage in round_.get("relay_stages") or ():
                        for entry in stage.get("episodes") or ():
                            eid = entry.get("episode")
                            if eid and eid not in ep_meta and eid in self._ep_summaries:
                                s = self._ep_summaries[eid]
                                ep_meta[eid] = (s.get("started_at"), s.get("best_local"))
                    for entry in round_.get("episodes") or ():
                        eid = entry.get("episode")
                        if eid and eid not in ep_meta and eid in self._ep_summaries:
                            s = self._ep_summaries[eid]
                            ep_meta[eid] = (s.get("started_at"), s.get("best_local"))
                cached_ancestry = self._evo_ancestry.get(run_id)
                cache_gen = self._cache_gen
            references: dict[str, Any] = {}
            for round_ in view["rounds"]:
                round_entries = [
                    *(entry for stage in (round_.get("relay_stages") or ()) for entry in (stage.get("episodes") or ())),
                    *(round_.get("episodes") or ()),
                ]
                for entry in round_entries:
                    ep_id = entry.get("episode")
                    if ep_id:
                        task_id = entry.get("task")
                        if task_id and task_id not in references and ep_id in ep_refs:
                            references[task_id] = ep_refs[ep_id]
                        meta = ep_meta.get(ep_id)
                        if meta is not None:
                            started_at, best_local = meta
                            if started_at is not None and entry.get("started_at") is None:
                                entry["started_at"] = started_at
                            if best_local is not None and entry.get("best_local") is None:
                                entry["best_local"] = best_local
            if cached_ancestry is None:
                cached_ancestry = ancestry(ledger, view["seed"]["digest"], exclude=run_id)
                with self._cache_lock:
                    if self._cache_gen == cache_gen:
                        self._evo_ancestry[run_id] = cached_ancestry
            view["ancestry"] = copy.deepcopy(cached_ancestry)
            view["spent"] = spent if spent is not None else spent_by(ledger, view)
        view["active"] = self._alive(run_id, include_rollover=True)
        view["rolling_over"] = self._is_rolling_over(run_id)
        view["verifying"] = self._alive(run_id, verifying=True)
        view["stale"] = not view["active"] and self._stale(view)
        with self._state_lock:
            recorded_error = self._errors.get(run_id)
            rollover_error = self._errors.get(f"rollover:{run_id}")
        durable_verify_err = (
            str(last_f.get("error") or "") or None
            if isinstance((view.get("verification") or {}).get("last_failure"), Mapping)
            and (last_f := (view.get("verification") or {}).get("last_failure"))
            else None
        )
        view["error"] = view.get("error") or durable_verify_err or recorded_error
        view["rollover_error"] = str(rollover_error)[:300] if rollover_error else None
        with self._cache_lock:
            all_views_snap = dict(self._evo_views)
        deferred_info = self._rollover_deferred_state(run_id, view, all_views=all_views_snap)
        view["rollover_deferred"] = bool(deferred_info)
        if deferred_info is not None:
            view["rollover_deferred_reason"] = deferred_info.get("reason")
            view["rollover_deferred_vm_remaining_hours"] = deferred_info.get("vm_remaining_hours")
        view["resumable"] = self.resumable(view)
        view["quota_exhausted"] = self._view_is_quota_exhausted(view, recorded_error=recorded_error)
        view["task_references"] = references
        view["resume_plan"] = self.resume_plan(view)
        return view

    def evolver_session(self, run_id: str, generation: str, *, steps: str | None = None,
                        stage: str | None = None, branch: str | None = None,
                        bootstrap: str | None = None) -> dict[str, Any]:
        from .evolution.process import evolver_session, parse_evolver_selector

        boot_flag = False
        if bootstrap is not None and bootstrap != "":
            low = bootstrap.strip().lower()
            if low in ("1", "true", "yes"):
                boot_flag = True
            elif low in ("0", "false", "no"):
                boot_flag = False
            else:
                raise ApiError(HTTPStatus.BAD_REQUEST, "bootstrap must be a boolean")
        try:
            gen_num, stage_num, want_bootstrap = parse_evolver_selector(
                generation, stage=stage, bootstrap=boot_flag,
            )
        except ValueError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from None
        branch_num: int | None = None
        if branch is not None and branch != "":
            if not (branch.isascii() and branch.isdigit()) or int(branch) < 1:
                raise ApiError(HTTPStatus.BAD_REQUEST, "branch must be a positive whole number")
            branch_num = int(branch)
        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
        with self._cache_lock:
            view = self._evo_views.get(run_id)
        if view is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"no evolution run {run_id}")
        found = evolver_session(
            view,
            gen_num,
            steps=steps not in ("0", "false", "no"),
            stage=stage_num,
            branch=branch_num,
            bootstrap=want_bootstrap,
        )
        if found is None:
            if want_bootstrap:
                step_desc = f" step {stage_num}" if stage_num is not None else ""
                raise ApiError(
                    HTTPStatus.NOT_FOUND,
                    f"{run_id} has no finished bootstrap evolver session{step_desc} in generation {gen_num}",
                )
            raise ApiError(HTTPStatus.NOT_FOUND, f"{run_id} has no finished evolver session in generation {generation}")
        return found

    def start_evolution(self, body: dict[str, Any]) -> dict[str, Any]:
        from .episodes.gateway import GatewayTimeouts
        from .episodes.judge import Limits
        from .evolution import Evolution, EvolveConfig
        from .task.suite import suite_spec

        # Reserve a pending start under a short lock; perform config parsing, model network probes,
        # and initial ledger write outside ``_jobs`` so concurrent status/stop/close calls never stall.
        start_token = f"starting:{uuid.uuid4().hex[:12]}"
        with self._jobs:
            if self._closing.is_set():
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            self._starting.add(start_token)
        try:
            try:
                vm_override = _extract_vm_lifetime_overrides(body)
                vm_safe_deadline, _vm_born, _min_vm_hours = _resolve_vm_lifetime(body)
                values = {key: kind(body[key]) for key, kind in EVOLVE_FIELDS.items()
                          if body.get(key) not in (None, "")}
                if vm_safe_deadline is not None:
                    if values.get("deadline_unix") is not None:
                        values["deadline_unix"] = min(float(values["deadline_unix"]), vm_safe_deadline)
                    else:
                        values["deadline_unix"] = vm_safe_deadline
                mt_enabled = bool(values.get("model_tools_enabled", False))
                if mt_enabled:
                    values.setdefault("model_acquire_enabled", DEFAULT_MODEL_ACQUIRE_ENABLED)
                else:
                    values["model_acquire_enabled"] = False
                values.setdefault("model_pretrained_enabled", DEFAULT_MODEL_PRETRAINED_ENABLED)
                values.setdefault("model_training_enabled", DEFAULT_MODEL_TRAINING_ENABLED)
                raw_limits = dict(body.get("limits")) if isinstance(body.get("limits"), dict) else {}
                limit_vals = {key: kind(raw_limits[key]) for key, kind in LIMIT_FIELDS.items()
                              if raw_limits.get(key) not in (None, "")}
                for key, kind in LIMIT_FIELDS.items():
                    if body.get(key) not in (None, ""):
                        limit_vals[key] = kind(body[key])
                if limit_vals:
                    values["limits"] = Limits(**limit_vals)
                raw_timeouts = dict(body.get("timeouts")) if isinstance(body.get("timeouts"), dict) else {}
                timeout_vals = {key: kind(raw_timeouts[key]) for key, kind in TIMEOUT_FIELDS.items()
                                if raw_timeouts.get(key) not in (None, "")}
                for key, kind in TIMEOUT_FIELDS.items():
                    if body.get(key) not in (None, ""):
                        timeout_vals[key] = kind(body[key])
                if timeout_vals:
                    values["timeouts"] = GatewayTimeouts(**timeout_vals)
                suite = suite_spec(str(body["suite"]))
                auto_verify_req = bool(values.get("auto_verify_on_finish", False))
                readiness = _suite_readiness(suite, validate_holdout_open=auto_verify_req)
                if not readiness["train_data_ready"]:
                    missing = readiness["train_missing_datasets"]
                    hints = list(dict.fromkeys(_dataset_fetch_hint(ds) for ds in missing))
                    raise ApiError(
                        HTTPStatus.BAD_REQUEST,
                        f"任务组 {suite.id} 缺少本地训练数据（missing training datasets: {', '.join(missing)}）。"
                        f"请先拉取或放置数据后再启动 / Fetch or place data before starting: {'; '.join(hints)}",
                    )
                if auto_verify_req and readiness.get("holdout_open_errors"):
                    err_items = "; ".join(
                        f"{tid}: {msg}" for tid, msg in sorted(readiness["holdout_open_errors"].items())
                    )
                    raise ApiError(
                        HTTPStatus.BAD_REQUEST,
                        f"任务组 {suite.id} 留出任务分区无法打开（holdout Bench.open failed: {err_items}）。"
                        "请检查留出数据完整性或关闭 auto_verify_on_finish 后再启动。",
                    )
                values.setdefault("repeats", suite.repeats)  # the suite's design
                from .evolution import loop as _evo_loop

                dc_fields = getattr(_evo_loop.EvolveConfig, "__dataclass_fields__", None)
                default_conc_raw = (
                    dc_fields["concurrency"].default
                    if isinstance(dc_fields, Mapping) and "concurrency" in dc_fields
                    else 4
                )
                default_conc = (
                    int(default_conc_raw)
                    if isinstance(default_conc_raw, int) and not isinstance(default_conc_raw, bool)
                    else 4
                )
                req_conc = int(values["concurrency"]) if "concurrency" in values else default_conc
                runtime_hw = _evo_loop.detect_runtime_hardware(str(values.get("model_device") or "auto"))
                hw_conc_rec = _evo_loop.recommend_hardware_concurrency(
                    req_conc,
                    runtime_hw,
                    model_tools_enabled=mt_enabled,
                )
                if hw_conc_rec.get("clamped"):
                    values["concurrency"] = int(hw_conc_rec["recommended_concurrency"])
                    _LOG.warning(
                        "Hardware-aware concurrency clamp on start_evolution (%s): %s",
                        suite.id,
                        hw_conc_rec.get("reason") or f"{req_conc}->{values['concurrency']}",
                    )
                if (
                    mt_enabled
                    and not hw_conc_rec.get("forced")
                    and hw_conc_rec.get("recommended_max_gpu_jobs")
                ):
                    from .episodes.governor import configure_gpu_limit

                    configure_gpu_limit(int(hw_conc_rec["recommended_max_gpu_jobs"]))
                config = EvolveConfig(suite=str(body["suite"]), method_registry=environ.get("ECOGYM_METHOD_REGISTRY"),
                                      **values)
                evolution = Evolution(config, self.ledger_path)
                if hasattr(evolution, "_hardware_concurrency_report"):
                    evolution._hardware_concurrency_report = dict(hw_conc_rec)
                run_id = evolution.start(label=str(body.get("label", ""))[:200])
                if vm_override:
                    with self._state_lock:
                        self._vm_lifetime_overrides[run_id] = dict(vm_override)
            except (KeyError, TypeError, ValueError, OSError) as error:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
            closing = False
            with self._jobs:
                if self._closing.is_set():
                    closing = True
                else:
                    self._launch(run_id, evolution)
                    self._starting.discard(start_token)
                    self._starting_done.notify_all()
            if closing:
                with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                    ledger.append(run_id, "evolve_failed", {
                        "error": "the service shut down before the run thread started",
                        "stopped": True,
                        "reason": "shutdown",
                    })
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
        finally:
            with self._jobs:
                if start_token in self._starting:
                    self._starting.discard(start_token)
                    self._starting_done.notify_all()
        return {
            "run_id": run_id,
            **({"hardware_concurrency": hw_conc_rec} if hw_conc_rec.get("clamped") else {}),
        }

    def _launch(self, run_id: str, evolution: Any) -> None:
        """Start a run's thread; the caller holds ``_jobs``. The thread forgets the run when it ends."""

        stop = threading.Event()

        def work() -> None:
            completed_cleanly = False
            try:
                run_result = evolution.run(run_id, stop=stop.is_set)
                completed_cleanly = True
                if isinstance(run_result, Mapping):
                    hv_err = str(run_result.get("holdout_verification_error") or "").strip()
                    if hv_err:
                        _LOG.warning("Holdout auto-verification failed for %s: %s", run_id, hv_err)
                        with self._state_lock:
                            self._errors[run_id] = f"verification failed: {hv_err}"
            except Exception as error:  # logged as evolve_failed by the loop
                with self._state_lock:
                    self._errors[run_id] = f"{type(error).__name__}: {error}"
            finally:
                should_rollover = False
                cur_thread = threading.current_thread()
                with self._jobs:  # a finished run keeps no benches or predictions in memory
                    if completed_cleanly and not self._closing.is_set():
                        self._rollover_threads.add(cur_thread)
                        self._rolling_over[run_id] = cur_thread
                        should_rollover = True
                    if self._evolutions.get(run_id) is evolution:
                        del self._evolutions[run_id], self._stops[run_id], self._threads[run_id]
            if should_rollover:
                try:
                    self._maybe_trigger_rollover(run_id)
                except Exception as error:
                    with self._state_lock:
                        self._errors[f"rollover:{run_id}"] = f"{type(error).__name__}: {error}"
                finally:
                    with self._jobs:
                        if self._rolling_over.get(run_id) is cur_thread:
                            self._rolling_over.pop(run_id, None)
                        self._rollover_threads.discard(cur_thread)
            self._release_idle_model_workers_if_quiescent()

        thread = threading.Thread(target=work, name=run_id, daemon=True)
        self._stops[run_id] = stop
        self._threads[run_id] = thread
        self._evolutions[run_id] = evolution
        thread.start()

    def resume_evolution(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Continue after the last finished round; the interrupted round starts again."""

        concurrency: int | None = None
        model: str | None = None
        evolver_model: str | None = None
        deadline_unix: float | None = None
        holdout_verify_reserve_seconds: float | None = None
        auto_verify_on_finish: bool | None = None
        try:
            vm_override = _extract_vm_lifetime_overrides(body)
            vm_safe_deadline, _vm_born, _min_vm_hours = _resolve_vm_lifetime(body)
            if body.get("concurrency") not in (None, ""):
                concurrency = _int(body["concurrency"])
            if body.get("model") not in (None, ""):
                if not isinstance(body["model"], str):
                    raise TypeError("model must be a string")
                model = body["model"].strip()
                if not model:
                    raise ValueError("model must be a non-empty string")
            if body.get("evolver_model") not in (None, ""):
                if not isinstance(body["evolver_model"], str):
                    raise TypeError("evolver_model must be a string")
                evolver_model = body["evolver_model"].strip()
                if not evolver_model:
                    raise ValueError("evolver_model must be a non-empty string")
            if body.get("deadline_unix") not in (None, ""):
                deadline_unix = _float(body["deadline_unix"])
            if vm_safe_deadline is not None and deadline_unix is not None:
                deadline_unix = min(deadline_unix, vm_safe_deadline)
            if body.get("holdout_verify_reserve_seconds") not in (None, ""):
                holdout_verify_reserve_seconds = _float(body["holdout_verify_reserve_seconds"])
            if body.get("auto_verify_on_finish") not in (None, ""):
                auto_verify_on_finish = _flag(body["auto_verify_on_finish"])
        except (TypeError, ValueError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
        effective_deadline = self._resume(
            run_id,
            force=_flag(body.get("force")),
            by="user",
            concurrency=concurrency,
            model=model,
            evolver_model=evolver_model,
            deadline_unix=deadline_unix,
            holdout_verify_reserve_seconds=holdout_verify_reserve_seconds,
            auto_verify_on_finish=auto_verify_on_finish,
            vm_safe_deadline=vm_safe_deadline,
        )
        if vm_override:
            with self._state_lock:
                existing_ov = dict(self._vm_lifetime_overrides.get(run_id) or {})
                existing_ov.update(vm_override)
                self._vm_lifetime_overrides[run_id] = existing_ov
        applied = {
            key: value
            for key, value in (
                ("concurrency", concurrency),
                ("model", model),
                ("evolver_model", evolver_model),
                ("deadline_unix", effective_deadline),
                ("holdout_verify_reserve_seconds", holdout_verify_reserve_seconds),
                ("auto_verify_on_finish", auto_verify_on_finish),
            )
            if value is not None
        }
        return {"run_id": run_id, "resumed": True, **applied}

    def _resume(
        self,
        run_id: str,
        *,
        force: bool = False,
        by: str = "user",
        why: str | None = None,
        expect: int | None = None,
        concurrency: int | None = None,
        model: str | None = None,
        evolver_model: str | None = None,
        deadline_unix: float | None = None,
        holdout_verify_reserve_seconds: float | None = None,
        auto_verify_on_finish: bool | None = None,
        vm_safe_deadline: float | None = None,
    ) -> float | None:
        """Launch a stopped run again, recorded first (``loop.claim_resume``) so that no other process continues it
        too. ``expect``: only if the run's newest event is still that one (the automatic resume decided on it)."""

        from .episodes import providers
        from .evolution import Evolution, EvolveConfig, fold
        from .evolution.loop import RunBusy, _preflight_model_tools, claim_resume

        if vm_safe_deadline is None:
            vm_safe_deadline, _env_born, _env_min_h = _resolve_vm_lifetime()

        overrides: dict[str, Any] = {}
        if concurrency is not None:
            overrides["concurrency"] = concurrency
        if model is not None:
            overrides["model"] = model
        if evolver_model is not None:
            overrides["evolver_model"] = evolver_model
        if deadline_unix is not None:
            overrides["deadline_unix"] = (
                min(float(deadline_unix), vm_safe_deadline)
                if vm_safe_deadline is not None
                else float(deadline_unix)
            )
        if holdout_verify_reserve_seconds is not None:
            overrides["holdout_verify_reserve_seconds"] = holdout_verify_reserve_seconds
        if auto_verify_on_finish is not None:
            overrides["auto_verify_on_finish"] = auto_verify_on_finish

        # Reserve a pending resume under a short lock; perform ledger reads, model route checks,
        # MethodRegistry/model-tool preflight, and claim_resume outside ``_jobs`` so concurrent
        # status/stop/close calls never stall behind I/O or subprocess checks.
        resume_token = f"resuming:{run_id}"
        with self._jobs:
            if self._closing.is_set():  # close() takes its snapshot of the runs under _jobs after setting this
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            if self._alive(run_id) or self._alive(run_id, verifying=True) or resume_token in self._starting:
                raise ApiError(HTTPStatus.CONFLICT, f"{run_id} is already running in this service")
            self._starting.add(resume_token)
        try:
            with Ledger(self.ledger_path) as ledger:
                events = ledger.events(run_id)
            if not events or events[0].kind != "evolve_started":
                raise ApiError(HTTPStatus.NOT_FOUND, f"no evolution run {run_id}")
            try:  # a config this version cannot run fails before anything is recorded
                cfg_dict = dict(fold(events)["config"])
                if vm_safe_deadline is not None and "deadline_unix" not in overrides:
                    existing_dl = cfg_dict.get("deadline_unix")
                    if existing_dl is None or float(existing_dl) > vm_safe_deadline:
                        overrides["deadline_unix"] = vm_safe_deadline
                cfg_dict.update(overrides)
                config = EvolveConfig.from_dict(cfg_dict)
                for ref in dict.fromkeys(r for r in (model, evolver_model) if r is not None):
                    providers.check(ref)
                evolution = Evolution(config, self.ledger_path)
                _preflight_model_tools(evolution.config)
            except (KeyError, TypeError, ValueError, OSError) as error:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
            if self._closing.is_set():
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            extra_claim = {k: v for k, v in overrides.items() if k != "concurrency"}
            try:  # the run reads as running in this process from here on, for every other process too
                claim_resume(
                    self.ledger_path,
                    run_id,
                    by=by,
                    why=why,
                    force=force,
                    expect=events[-1].seq if expect is None else expect,
                    concurrency=concurrency,
                    **extra_claim,
                )
            except (ValueError, RunBusy, LedgerConflict) as error:
                raise ApiError(HTTPStatus.CONFLICT, f"{error}" + ("; resume with force" if isinstance(error, RunBusy)
                                                                  else "")) from None
            closing = False
            with self._jobs:
                if self._closing.is_set():
                    closing = True
                else:
                    with self._state_lock:
                        self._errors.pop(run_id, None)
                    self._launch(run_id, evolution)
                    self._starting.discard(resume_token)
                    self._starting_done.notify_all()
            if closing:
                self._append_shutdown_failed_cas(
                    run_id,
                    error="the service shut down before the resumed run thread started",
                    reason="shutdown",
                )
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            return overrides.get("deadline_unix")
        finally:
            with self._jobs:
                if resume_token in self._starting:
                    self._starting.discard(resume_token)
                    self._starting_done.notify_all()

    def resumable(self, view: dict[str, Any]) -> str | None:
        """Why the service may resume this run by itself, or None: the run asked for it (``auto_resume``), runs
        nowhere and stopped for a reason that passes: a shutdown of the service, an outage of the model service,
        or a process of this machine that is gone (a crash, a restart of the machine)."""

        from .evolution import EvolveConfig
        from .evolution.loop import compute_holdout_verify_reserve_seconds, stale

        run_id = view["run_id"]
        if self._alive(run_id) or self._alive(run_id, verifying=True) or view["status"] == "finished" \
                or view.get("result") is not None:
            return None
        try:
            cfg = EvolveConfig.from_dict(view["config"])
            if not cfg.auto_resume:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        if cfg.deadline_unix is not None:
            seed_dig = str(
                ((view.get("seed") or {}) if isinstance(view.get("seed"), Mapping) else {}).get("digest") or ""
            )
            inc_dig = str(view.get("incumbent") or "")
            has_adopted = bool(inc_dig and seed_dig and inc_dig != seed_dig) or bool(view.get("adoptions"))
            reserve = compute_holdout_verify_reserve_seconds(
                cfg,
                view,
                assume_two_arms=has_adopted,
            )
            if float(cfg.deadline_unix) - time.time() <= reserve + AUTO_RESUME_DEADLINE_MARGIN_SECONDS:
                return None
        if sum(1 for item in view.get("resumes", []) if item.get("by") == "auto") >= AUTO_RESUME_LIMIT:
            return None
        reason = view.get("stop_reason")
        if view["status"] == "stopped" and reason in ("shutdown", "deadline_relay_checkpoint"):
            return str(reason)
        if view["status"] == "failed" and reason == "service_down":
            return "service_down"
        owner_host = (view.get("owner") or {}).get("host")
        same_host = owner_host == socket.gethostname()
        vm_handoff = bool(_parse_optional_env_float("ECOGYM_VM_BORN_TS"))
        if view["status"] == "running" and (same_host or vm_handoff) and stale(view):
            return "stale"
        return None

    def resume_stopped(self, *, dry: bool = False) -> list[dict[str, Any]]:
        """Resume (or, ``dry``, only list) every run ``resumable`` says may go on; a run that stopped for an
        outage only once its models answer again."""

        from .episodes import providers
        from .evolution import EvolveConfig
        from .evolution.loop import run_models

        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
        with self._cache_lock:
            views = [copy.deepcopy(self._evo_views[rid]) for rid in self._evo_order if rid in self._evo_views]
        found = []
        for view in views:
            why = self.resumable(view)
            if why is None:
                with self._state_lock:
                    self._resume_notes.pop(view["run_id"], None)
                continue
            item: dict[str, Any] = {"run_id": view["run_id"], "why": why, "at": datetime.now(UTC).isoformat()}
            if why == "service_down":
                target_harness = view.get("incumbent") or view["seed"]["digest"]
                use_quota_probe = self._view_is_quota_exhausted(view)
                silent = []
                for ref in run_models(EvolveConfig.from_dict(view["config"]), target_harness):
                    if use_quota_probe:
                        try:
                            ans_state = providers.answers(ref, quota_probe=True)[0]
                        except TypeError:
                            ans_state = providers.answers(ref)[0]
                    else:
                        ans_state = providers.answers(ref)[0]
                    if ans_state != "ok":
                        silent.append(ref)
                if silent:
                    item.update(resumed=False, waiting_for=silent)
            if "resumed" not in item and dry:
                item["resumed"] = False
            elif "resumed" not in item:
                try:
                    self._resume(view["run_id"], by="auto", why=why, expect=view["last_seq"])
                    item["resumed"] = True
                except ApiError as error:
                    item.update(resumed=False, error=str(error))
            with self._state_lock:
                self._resume_notes[view["run_id"]] = item
            found.append(item)
        return found

    def resume_plan(self, view: dict[str, Any]) -> dict[str, Any] | None:
        """Whether this service will continue a stopped run by itself, for the panel: why it may, whether its
        automatic resume is on, how many automatic resumes are left, and what its last look found (the models it
        waits for, or why it could not resume)."""

        why = self.resumable(view)
        if why is None:
            return None
        used = sum(1 for item in view.get("resumes", []) if item.get("by") == "auto")
        with self._state_lock:
            note = dict(self._resume_notes.get(view["run_id"]) or {})
        return {"why": why, "enabled": self.auto_resuming, "left": AUTO_RESUME_LIMIT - used,
                "every_seconds": AUTO_RESUME_EVERY, "checked_at": note.get("at"),
                "waiting_for": note.get("waiting_for"), "error": note.get("error")}

    @staticmethod
    def _rollover_children_by_parent(views: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
        """Map ``parent_run_id -> child_run_id`` across folded ledger views (covering both explicit
        ``rollover_triggered`` events and child ``parent_run_id`` links)."""

        children: dict[str, str] = {}
        for rid, view in views.items():
            if not isinstance(view, Mapping):
                continue
            explicit_child = view.get("rollover_child_run_id")
            if isinstance(explicit_child, str) and explicit_child.strip():
                children[rid] = explicit_child.strip()
        for rid, view in views.items():
            if not isinstance(view, Mapping):
                continue
            cfg_map = view.get("config") if isinstance(view.get("config"), Mapping) else {}
            parent = view.get("parent_run_id") or cfg_map.get("parent_run_id")
            if isinstance(parent, str) and parent.strip() and parent.strip() not in children:
                children[parent.strip()] = rid
        return children

    @staticmethod
    def _format_rollover_label(base_label: str, rollover_index: int) -> str:
        cleaned = re.sub(r"\s*\[rollover\s+#\d+\]\s*$", "", str(base_label or "").strip())
        tag = f"[rollover #{rollover_index}]"
        if not cleaned:
            return tag
        max_base = max(0, 200 - len(tag) - 1)
        return f"{cleaned[:max_base]} {tag}".strip()

    def rollover_eligible(
        self,
        view: Mapping[str, Any],
        *,
        all_views: Mapping[str, Mapping[str, Any]] | None = None,
        allow_legacy_rollover: bool = False,
        max_rollovers: int | None = None,
        allow_incomplete_holdout: bool = False,
        incomplete_holdout_attempts: int = 0,
    ) -> dict[str, Any] | None:
        """Return the chained rollover launch plan if ``view`` qualifies for automatic continuation, else None.

        Triggers strictly when:
        1. ``status == "finished"`` and ``result["reason"] == "wall_clock_deadline"``
           (or ``allow_legacy_rollover=True`` with ``reason == ""`` and ``ended_early=True`` for pre-reason
           ledgers; NEVER matches ``consecutive_no_candidates_circuit_breaker`` or other non-deadline reasons);
        2. ``last_generation < planned_generations``;
        3. ``auto_rollover is True`` (or ``allow_legacy_rollover=True`` for pre-V40 ledgers) and
           ``rollover_index < eff_max_rollovers``;
        4. If ``auto_verify_on_finish`` is enabled and the suite has holdout tasks, holdout verification
           has settled (completed or durably failed) and is no longer actively verifying;
        5. No child run already has ``parent_run_id == run_id`` (and ``rollover_child_run_id`` is unset);
        6. No active or non-stale running evolution already exists on the same suite/chain.
        """

        from .evolution import EvolveConfig
        from .evolution.fold import finished_rounds

        run_id = str(view.get("run_id") or "").strip()
        if not run_id or view.get("status") != "finished":
            return None
        result = view.get("result")
        if not isinstance(result, Mapping):
            return None
        reason = str(result.get("reason") or "").strip()
        is_legacy_wall_clock = bool(allow_legacy_rollover and reason == "" and bool(view.get("ended_early")))
        if reason != "wall_clock_deadline" and not is_legacy_wall_clock:
            return None
        if self._alive(run_id) or self._alive(run_id, verifying=True):
            return None
        with self._jobs:
            if f"resuming:{run_id}" in self._starting:
                return None
        try:
            cfg = EvolveConfig.from_dict(dict(view.get("config") or {}))
        except (KeyError, TypeError, ValueError):
            return None
        if not bool(cfg.auto_rollover) and not allow_legacy_rollover:
            return None
        prev_idx = int(cfg.rollover_index or 0)
        eff_max_rollovers = (
            int(max_rollovers)
            if max_rollovers is not None and int(max_rollovers) >= 0
            else int(cfg.max_rollovers)
        )
        if prev_idx >= eff_max_rollovers:
            return None
        raw_planned = result.get("planned_generations")
        planned_gens = (
            int(raw_planned)
            if isinstance(raw_planned, int) and not isinstance(raw_planned, bool) and raw_planned > 0
            else int(cfg.generations)
        )
        raw_last = result.get("last_generation")
        if isinstance(raw_last, int) and not isinstance(raw_last, bool):
            last_gen = int(raw_last)
        else:
            done_gens = [int(r.get("generation") or 0) for r in finished_rounds(view)]
            last_gen = max(done_gens) if done_gens else -1
        if last_gen >= planned_gens:
            return None
        remaining_gens = max(1, planned_gens - max(0, last_gen))

        suite_obj = view.get("suite") if isinstance(view.get("suite"), Mapping) else {}
        suite_id = str(suite_obj.get("id") or cfg.suite or "").strip()
        holdout_tasks = int(suite_obj.get("holdout_tasks") or 0)
        if not suite_id:
            return None

        if bool(cfg.auto_verify_on_finish) and holdout_tasks > 0:
            ver = view.get("verification") if isinstance(view.get("verification"), Mapping) else {}
            held = ver.get("holdout")
            failures = ver.get("failures") if isinstance(ver.get("failures"), Mapping) else {}
            held_incomplete_non_quota = (
                isinstance(held, Mapping)
                and held.get("complete") is False
                and not bool(held.get("quota_exhausted"))
                and str(held.get("aborted_reason") or "") != "quota_exhausted"
            )
            holdout_settled = (
                (isinstance(held, Mapping) and held.get("complete") is not False)
                or bool(failures.get("holdout"))
                or (
                    held_incomplete_non_quota
                    and (
                        allow_incomplete_holdout
                        or int(incomplete_holdout_attempts) >= HOLDOUT_INCOMPLETE_UNBLOCK_ATTEMPTS
                    )
                )
            )
            if not holdout_settled:
                return None

        if view.get("rollover_child_run_id"):
            return None
        views_map = all_views if all_views is not None else {}
        children = self._rollover_children_by_parent(views_map)
        if run_id in children:
            return None

        for other_id, other_view in views_map.items():
            if other_id == run_id or not isinstance(other_view, Mapping):
                continue
            other_suite_obj = other_view.get("suite") if isinstance(other_view.get("suite"), Mapping) else {}
            other_cfg = other_view.get("config") if isinstance(other_view.get("config"), Mapping) else {}
            other_suite = str(other_suite_obj.get("id") or other_cfg.get("suite") or "").strip()
            if other_suite != suite_id:
                continue
            if self._alive(other_id, include_rollover=True) or self._alive(other_id, verifying=True):
                return None
            with self._jobs:
                if f"resuming:{other_id}" in self._starting:
                    return None
            if other_view.get("status") == "running" and not self._stale(dict(other_view)):
                return None

        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        prev_incumbent = str(view.get("incumbent") or seed_obj.get("digest") or "").strip()
        if not prev_incumbent:
            return None
        return {
            "parent_run_id": run_id,
            "suite": suite_id,
            "harness": prev_incumbent,
            "generations": remaining_gens,
            "planned_generations": planned_gens,
            "last_generation": last_gen,
            "rollover_index": prev_idx + 1,
            "rollover_session_hours": float(cfg.rollover_session_hours),
            "max_rollovers": int(cfg.max_rollovers),
        }

    def _maybe_trigger_rollover(
        self,
        run_id: str,
        *,
        dry: bool = False,
        concurrency: int | None = None,
        rollover_session_hours: float | None = None,
        max_rollovers: int | None = None,
        allow_legacy_rollover: bool = False,
        allow_incomplete_holdout: bool = False,
        vm_born_ts: float | None = None,
        vm_hard_cap_hours: float | None = None,
        min_rollover_vm_hours: float | None = None,
    ) -> dict[str, Any] | None:
        """Idempotently launch a chained continuation session after a ``wall_clock_deadline`` finish.

        Acquires ``self._rollover_lock``, re-reads the ledger to confirm no child already exists for
        ``run_id`` and no active evolution is running on the same suite/chain, checks remaining host VM
        lifetime (deferring cleanly when an expiring Colab VM has ``< min_rollover_vm_hours`` left),
        starts the child session via ``start_evolution`` with VM-clamped ``deadline_unix``, and records
        a durable ``rollover_triggered`` link on ``run_id``.
        """

        with self._rollover_lock:
            if self._closing.is_set():
                return None
            with Ledger(self.ledger_path) as ledger:
                self._sync_read_model(ledger)
                incomplete_hv_attempts = self._incomplete_holdout_attempts(ledger, run_id)
            with self._cache_lock:
                all_views = {rid: copy.deepcopy(v) for rid, v in self._evo_views.items()}
            view = all_views.get(run_id)
            if view is None:
                return None
            plan = self.rollover_eligible(
                view,
                all_views=all_views,
                allow_legacy_rollover=allow_legacy_rollover,
                max_rollovers=max_rollovers,
                allow_incomplete_holdout=allow_incomplete_holdout,
                incomplete_holdout_attempts=incomplete_hv_attempts,
            )
            if plan is None:
                return None
            eff_hours = (
                float(rollover_session_hours)
                if rollover_session_hours is not None
                and math.isfinite(float(rollover_session_hours))
                and float(rollover_session_hours) > 0.0
                else float(plan["rollover_session_hours"])
            )
            eff_max_rollovers = (
                int(max_rollovers)
                if max_rollovers is not None and int(max_rollovers) >= 0
                else int(plan["max_rollovers"])
            )
            if int(plan["rollover_index"]) > eff_max_rollovers:
                return None
            with self._state_lock:
                run_vm_ov = dict(self._vm_lifetime_overrides.get(run_id) or {})
            eff_vm_born_ts = vm_born_ts if vm_born_ts is not None else run_vm_ov.get("vm_born_ts")
            eff_vm_hard_cap_hours = (
                vm_hard_cap_hours if vm_hard_cap_hours is not None else run_vm_ov.get("vm_hard_cap_hours")
            )
            eff_min_rollover_vm_hours = (
                min_rollover_vm_hours
                if min_rollover_vm_hours is not None
                else run_vm_ov.get("min_rollover_vm_hours")
            )
            vm_safe_deadline, _vm_born, eff_min_vm_hours = _resolve_vm_lifetime(
                vm_born_ts=eff_vm_born_ts,
                vm_hard_cap_hours=eff_vm_hard_cap_hours,
                min_rollover_vm_hours=eff_min_rollover_vm_hours,
            )
            if vm_safe_deadline is not None:
                vm_remaining_s = vm_safe_deadline - time.time()
                vm_remaining_hours = max(0.0, vm_remaining_s) / 3600.0
                if vm_remaining_s < eff_min_vm_hours * 3600.0:
                    defer_info = {
                        "deferred": True,
                        "reason": "insufficient_vm_lifetime",
                        "vm_remaining_hours": round(vm_remaining_hours, 3),
                        "min_rollover_vm_hours": round(eff_min_vm_hours, 3),
                        "vm_safe_deadline": round(vm_safe_deadline, 3),
                        "at": datetime.now(UTC).isoformat(),
                    }
                    if not dry:
                        with self._state_lock:
                            self._rollover_deferred[run_id] = defer_info
                        _LOG.warning(
                            "Deferring same-VM rollover for %s: %.2fh remaining < %.2fh minimum VM lifetime",
                            run_id,
                            vm_remaining_hours,
                            eff_min_vm_hours,
                        )
                    return {
                        **plan,
                        "rollover_session_hours": eff_hours,
                        "max_rollovers": eff_max_rollovers,
                        "triggered": False,
                        "deferred": True,
                        "reason": "insufficient_vm_lifetime",
                        "vm_remaining_hours": round(vm_remaining_hours, 3),
                        "min_rollover_vm_hours": round(eff_min_vm_hours, 3),
                        "vm_safe_deadline": round(vm_safe_deadline, 3),
                    }
            if dry:
                return {
                    **plan,
                    "rollover_session_hours": eff_hours,
                    "max_rollovers": eff_max_rollovers,
                    "triggered": False,
                }

            parent_cfg = dict(view.get("config") or {})
            child_body: dict[str, Any] = {}
            for key in EVOLVE_FIELDS:
                if key in parent_cfg and parent_cfg[key] is not None:
                    child_body[key] = parent_cfg[key]
            if isinstance(parent_cfg.get("limits"), Mapping):
                child_body["limits"] = dict(parent_cfg["limits"])
            if isinstance(parent_cfg.get("timeouts"), Mapping):
                child_body["timeouts"] = dict(parent_cfg["timeouts"])

            child_deadline = time.time() + eff_hours * 3600.0
            if vm_safe_deadline is not None:
                child_deadline = min(child_deadline, vm_safe_deadline)
            child_body.update({
                "suite": plan["suite"],
                "label": self._format_rollover_label(str(view.get("label") or ""), int(plan["rollover_index"])),
                "harness": plan["harness"],
                "use_prior_runs": True,
                "generations": int(plan["generations"]),
                "deadline_unix": child_deadline,
                "auto_rollover": True,
                "rollover_session_hours": eff_hours,
                "max_rollovers": eff_max_rollovers,
                "parent_run_id": run_id,
                "rollover_index": int(plan["rollover_index"]),
            })
            if concurrency is not None and int(concurrency) >= 1:
                child_body["concurrency"] = int(concurrency)

            # Hardware-tier & CPU/RAM awareness on rollovers: detect material GPU downgrade (e.g. A100 -> T4)
            # as well as host CPU/RAM/GPU concurrency caps and safely adapt while emitting structured telemetry.
            from .evolution import loop as _evo_loop

            current_hw = _evo_loop.detect_runtime_hardware(str(child_body.get("model_device") or "auto"))
            raw_parent_hw = view.get("hardware")
            parent_hw = _evo_loop.classify_gpu_tier(raw_parent_hw) if isinstance(raw_parent_hw, Mapping) else None
            mt_rollover = bool(child_body.get("model_tools_enabled", False))
            orig_conc = int(child_body.get("concurrency") or parent_cfg.get("concurrency") or 8)
            hw_conc_rec = _evo_loop.recommend_hardware_concurrency(
                orig_conc,
                current_hw,
                model_tools_enabled=mt_rollover,
            )
            hw_downgrade_warning: dict[str, Any] | None = None
            if (
                mt_rollover
                and parent_hw is not None
                and int(parent_hw.get("tier_rank") or 0) > int(current_hw.get("tier_rank") or 0)
            ):
                cur_rank = int(current_hw.get("tier_rank") or 0)
                if cur_rank <= 0:
                    conc_cap = 2
                elif cur_rank == 1:
                    conc_cap = 4
                else:
                    conc_cap = 8
                adapted_conc = min(orig_conc, conc_cap)
                if not hw_conc_rec.get("forced"):
                    adapted_conc = min(adapted_conc, int(hw_conc_rec["recommended_concurrency"]))
                child_body["concurrency"] = adapted_conc
                rec_gpu_jobs = max(1, int(current_hw.get("recommended_max_gpu_jobs") or 1)) if cur_rank > 0 else 0
                prev_gpu_jobs_env = environ.get("ECOGYM_MAX_GPU_JOBS")
                adapted_gpu_jobs: int | None = None
                if cur_rank > 0 and rec_gpu_jobs > 0:
                    try:
                        prev_cap = int(prev_gpu_jobs_env) if prev_gpu_jobs_env else rec_gpu_jobs
                    except ValueError:
                        prev_cap = rec_gpu_jobs
                    adapted_gpu_jobs = min(prev_cap, rec_gpu_jobs)
                    os.environ["ECOGYM_MAX_GPU_JOBS"] = str(adapted_gpu_jobs)
                hw_downgrade_warning = {
                    "code": "rollover_gpu_tier_downgrade",
                    "parent_gpu_name": parent_hw.get("gpu_name"),
                    "parent_cuda_sm": parent_hw.get("cuda_sm"),
                    "parent_vram_gb": parent_hw.get("vram_gb"),
                    "parent_gpu_tier": parent_hw.get("gpu_tier"),
                    "current_gpu_name": current_hw.get("gpu_name"),
                    "current_cuda_sm": current_hw.get("cuda_sm"),
                    "current_vram_gb": current_hw.get("vram_gb"),
                    "current_gpu_tier": current_hw.get("gpu_tier"),
                    "original_concurrency": orig_conc,
                    "adapted_concurrency": adapted_conc,
                    **({"adapted_max_gpu_jobs": adapted_gpu_jobs} if adapted_gpu_jobs is not None else {}),
                    "message": (
                        "Rollover hardware tier downgrade detected ("
                        f"{parent_hw.get('gpu_name') or parent_hw.get('gpu_tier')} "
                        f"[{parent_hw.get('cuda_sm') or 'n/a'}] -> "
                        f"{current_hw.get('gpu_name') or current_hw.get('gpu_tier')} "
                        f"[{current_hw.get('cuda_sm') or 'n/a'}]): adapted concurrency {orig_conc}->{adapted_conc}"
                    ),
                }
                _LOG.warning("%s", hw_downgrade_warning["message"])
            elif (
                hw_conc_rec.get("clamped")
                and (parent_hw is not None or str(current_hw.get("device") or "").lower() == "cuda")
            ):
                child_body["concurrency"] = int(hw_conc_rec["recommended_concurrency"])
                _LOG.warning(
                    "Hardware-aware concurrency clamp on rollover (%s -> ri=%s): %s",
                    run_id,
                    plan["rollover_index"],
                    hw_conc_rec.get("reason") or f"{orig_conc}->{child_body['concurrency']}",
                )

            if eff_vm_born_ts is not None:
                child_body["vm_born_ts"] = eff_vm_born_ts
            if eff_vm_hard_cap_hours is not None:
                child_body["vm_hard_cap_hours"] = eff_vm_hard_cap_hours
            if eff_min_rollover_vm_hours is not None:
                child_body["min_rollover_vm_hours"] = eff_min_rollover_vm_hours
            started = self.start_evolution(child_body)
            child_run_id = str(started["run_id"])
            with self._state_lock:
                self._rollover_deferred.pop(run_id, None)
                self._errors.pop(f"rollover:{run_id}", None)
            with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "rollover_triggered",
                    {
                        "child_run_id": child_run_id,
                        "parent_run_id": run_id,
                        "rollover_index": int(plan["rollover_index"]),
                        "parent_incumbent": plan["harness"],
                        "remaining_generations": int(plan["generations"]),
                        "rollover_session_hours": eff_hours,
                        "deadline_unix": child_deadline,
                        "hardware": current_hw,
                        **({"hardware_concurrency": hw_conc_rec} if hw_conc_rec.get("clamped") else {}),
                        **({"parent_hardware": parent_hw} if parent_hw is not None else {}),
                        **(
                            {"hardware_downgrade_warning": hw_downgrade_warning}
                            if hw_downgrade_warning is not None
                            else {}
                        ),
                    },
                )
            self._broadcaster.wake()
            return {
                **plan,
                "child_run_id": child_run_id,
                "rollover_session_hours": eff_hours,
                "max_rollovers": eff_max_rollovers,
                "deadline_unix": child_deadline,
                "hardware": current_hw,
                **({"hardware_concurrency": hw_conc_rec} if hw_conc_rec.get("clamped") else {}),
                **(
                    {"hardware_downgrade_warning": hw_downgrade_warning}
                    if hw_downgrade_warning is not None
                    else {}
                ),
                "triggered": True,
            }

    def reconcile_rollovers(
        self,
        *,
        dry: bool = False,
        concurrency: int | None = None,
        rollover_session_hours: float | None = None,
        max_rollovers: int | None = None,
        allow_legacy_rollover: bool = False,
        allow_incomplete_holdout: bool = False,
        suites: Sequence[str] | None = None,
        vm_born_ts: float | None = None,
        vm_hard_cap_hours: float | None = None,
        min_rollover_vm_hours: float | None = None,
    ) -> list[dict[str, Any]]:
        """Scan persisted ledger runs and launch chained continuation sessions for any eligible
        ``wall_clock_deadline`` runs that ended with remaining generations (and ``auto_rollover=True``,
        or pre-V40 legacy runs when ``allow_legacy_rollover=True``)."""

        allowed_suites: set[str] | None = None
        if suites is not None:
            allowed_suites = {str(s).strip() for s in suites if str(s).strip()}
        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
            with self._cache_lock:
                order = list(reversed(self._evo_order))
                views = {rid: copy.deepcopy(v) for rid, v in self._evo_views.items()}
            incomplete_counts = {
                rid: self._incomplete_holdout_attempts(ledger, rid)
                for rid in order
                if rid in views
            }
        triggered: list[dict[str, Any]] = []
        for rid in order:
            view = views.get(rid)
            if view is None:
                continue
            if allowed_suites is not None:
                s_obj = view.get("suite") if isinstance(view.get("suite"), Mapping) else {}
                c_obj = view.get("config") if isinstance(view.get("config"), Mapping) else {}
                s_id = str(s_obj.get("id") or c_obj.get("suite") or "").strip()
                if s_id not in allowed_suites:
                    continue
            if (
                self.rollover_eligible(
                    view,
                    all_views=views,
                    allow_legacy_rollover=allow_legacy_rollover,
                    max_rollovers=max_rollovers,
                    allow_incomplete_holdout=allow_incomplete_holdout,
                    incomplete_holdout_attempts=incomplete_counts.get(rid, 0),
                )
                is None
            ):
                continue
            try:
                res = self._maybe_trigger_rollover(
                    rid,
                    dry=dry,
                    concurrency=concurrency,
                    rollover_session_hours=rollover_session_hours,
                    max_rollovers=max_rollovers,
                    allow_legacy_rollover=allow_legacy_rollover,
                    allow_incomplete_holdout=allow_incomplete_holdout,
                    vm_born_ts=vm_born_ts,
                    vm_hard_cap_hours=vm_hard_cap_hours,
                    min_rollover_vm_hours=min_rollover_vm_hours,
                )
            except ApiError as error:
                with self._state_lock:
                    self._errors[f"rollover:{rid}"] = str(error)[:500]
                triggered.append({"parent_run_id": rid, "triggered": False, "error": str(error)})
                continue
            if res is not None:
                triggered.append(res)
                if res.get("triggered"):
                    with Ledger(self.ledger_path) as ledger:
                        self._sync_read_model(ledger)
                    with self._cache_lock:
                        views = {k: copy.deepcopy(v) for k, v in self._evo_views.items()}
        return triggered

    def reconcile_rollovers_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """HTTP endpoint for startup/on-demand rollover reconciliation against the persisted ledger."""

        dry = _flag(body.get("dry")) if body.get("dry") not in (None, "") else False
        allow_legacy_rollover = (
            _flag(body.get("allow_legacy_rollover"))
            if body.get("allow_legacy_rollover") not in (None, "")
            else False
        )
        allow_incomplete_holdout = (
            _flag(body.get("allow_incomplete_holdout"))
            if body.get("allow_incomplete_holdout") not in (None, "")
            else False
        )
        concurrency: int | None = None
        rollover_session_hours: float | None = None
        max_rollovers: int | None = None
        suites: list[str] | None = None
        vm_born_ts: float | None = None
        vm_hard_cap_hours: float | None = None
        min_rollover_vm_hours: float | None = None
        try:
            _vm_dl, vm_born_ts, min_rollover_vm_hours = _resolve_vm_lifetime(body)
            if body.get("vm_hard_cap_hours") not in (None, ""):
                vm_hard_cap_hours = _float(body["vm_hard_cap_hours"])
            if body.get("concurrency") not in (None, ""):
                concurrency = _int(body["concurrency"])
                if concurrency < 1:
                    raise ValueError("concurrency must be a positive integer")
            if body.get("rollover_session_hours") not in (None, ""):
                rollover_session_hours = _float(body["rollover_session_hours"])
                if rollover_session_hours <= 0.0:
                    raise ValueError("rollover_session_hours must be positive")
            if body.get("max_rollovers") not in (None, ""):
                max_rollovers = _int(body["max_rollovers"])
                if max_rollovers < 0:
                    raise ValueError("max_rollovers must be non-negative")
            if body.get("suites") is not None:
                raw_suites = body["suites"]
                if not isinstance(raw_suites, (list, tuple)) or not all(isinstance(s, str) for s in raw_suites):
                    raise TypeError("suites must be a list of suite IDs")
                suites = [s.strip() for s in raw_suites if s.strip()]
        except (TypeError, ValueError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
        items = self.reconcile_rollovers(
            dry=dry,
            concurrency=concurrency,
            rollover_session_hours=rollover_session_hours,
            max_rollovers=max_rollovers,
            allow_legacy_rollover=allow_legacy_rollover,
            allow_incomplete_holdout=allow_incomplete_holdout,
            suites=suites,
            vm_born_ts=vm_born_ts,
            vm_hard_cap_hours=vm_hard_cap_hours,
            min_rollover_vm_hours=min_rollover_vm_hours,
        )
        return {"rollovers": items}

    def auto_resume(self) -> None:
        """Every ``AUTO_RESUME_EVERY`` seconds, from ``AUTO_RESUME_DELAY`` after the start: ``resume_stopped``
        and ``reconcile_rollovers``. ``ecogym serve`` runs this in a thread; ``close`` ends it."""

        self.auto_resuming = True
        if self._closing.wait(AUTO_RESUME_DELAY):
            return
        while True:
            try:
                self._prune_runtime_state()
                for item in self.resume_stopped():
                    if item.get("resumed"):
                        print(f"ecogym: resumed {item['run_id']} by itself ({item['why']})", flush=True)
                for item in self.reconcile_rollovers():
                    if item.get("triggered"):
                        print(
                            f"ecogym: auto-rollover {item['parent_run_id']} -> {item['child_run_id']} "
                            f"(index={item['rollover_index']}, remaining_gens={item['generations']})",
                            flush=True,
                        )
            except Exception:  # a scan that fails is tried again at the next one
                traceback.print_exc()
            if self._closing.wait(AUTO_RESUME_EVERY):
                return

    def abort(self, run_id: str) -> dict[str, Any]:
        with self._jobs:
            evolution, stop = self._evolutions.get(run_id), self._stops.get(run_id)
        if evolution is None or stop is None or not self._alive(run_id):
            raise ApiError(HTTPStatus.NOT_FOUND, f"{run_id} is not running in this service")
        evolution.stop_reason = "user"
        stop.set()
        evolution.cancel.set()
        return {"run_id": run_id, "aborting": True}

    def finish_evolution(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """End a stopped run where it is (``loop.finish_run``), so its result can be verified."""

        from .evolution.loop import RunBusy, finish_run

        with self._jobs:  # no resume of this service can start in between; other processes: finish_run's checks
            if self._alive(run_id) or self._alive(run_id, verifying=True) or f"resuming:{run_id}" in self._starting:
                raise ApiError(HTTPStatus.CONFLICT, f"{run_id} is running in this service; stop it first")
            try:
                result = finish_run(self.ledger_path, run_id, force=_flag(body.get("force")))
            except KeyError as error:
                raise ApiError(HTTPStatus.NOT_FOUND, str(error)) from None
            except (ValueError, RunBusy, LedgerConflict) as error:
                raise ApiError(HTTPStatus.CONFLICT, str(error)) from None
            with self._state_lock:
                self._errors.pop(run_id, None)
        return {"run_id": run_id, "finished": True, **result}

    def verify_evolution(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        from .evolution import fold, verify_holdout, verify_sealed
        from .evolution.verify import check_adoptions

        kind, stage = body.get("kind"), body.get("stage")
        allow_mixed_scope = _flag(body.get("allow_mixed_scope"))
        force = _flag(body.get("force"))
        concurrency: int | None = None
        if kind not in ("holdout", "sealed", "adoptions") or (kind == "sealed" and stage not in SEALED_ORDER):
            raise ApiError(HTTPStatus.BAD_REQUEST, "verify needs kind holdout, kind sealed with a sealed stage, "
                                                   "or kind adoptions")
        if allow_mixed_scope and kind != "sealed":
            raise ApiError(HTTPStatus.BAD_REQUEST, "allow_mixed_scope is only valid with kind sealed")
        if force and kind != "holdout":
            raise ApiError(HTTPStatus.BAD_REQUEST, "force is only valid with kind holdout")
        if body.get("concurrency") not in (None, ""):
            if kind != "holdout":
                raise ApiError(HTTPStatus.BAD_REQUEST, "concurrency is only valid with kind holdout")
            try:
                concurrency = _int(body["concurrency"])
            except (TypeError, ValueError):
                raise ApiError(HTTPStatus.BAD_REQUEST, "concurrency must be a positive whole number") from None
            if concurrency < 1:
                raise ApiError(HTTPStatus.BAD_REQUEST, "concurrency must be a positive whole number")
        with self._jobs:  # one at a time: verifications of runs that share a version claim the same exposures
            if self._closing.is_set():
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            busy = next((other for other, thread in self._verifying.items() if thread.is_alive()), None)
            if busy is not None:
                raise ApiError(HTTPStatus.CONFLICT, f"{run_id} is already being verified" if busy == run_id
                               else f"{busy} is being verified; verifications run one at a time")
            with Ledger(self.ledger_path) as ledger:
                events = ledger.events(run_id)
            if not events or events[0].kind != "evolve_started":
                raise ApiError(HTTPStatus.NOT_FOUND, f"no evolution run {run_id}")
            view = fold(events)
            if self._alive(run_id) or f"resuming:{run_id}" in self._starting:
                if kind == "adoptions":
                    raise ApiError(HTTPStatus.CONFLICT, f"{run_id} is running; it checks its adoptions itself")
                raise ApiError(
                    HTTPStatus.CONFLICT,
                    f"{run_id} is still active in this service (finishing or auto-verifying)",
                )
            if kind == "adoptions":  # the loop checks between rounds: only a run nobody runs is checked here
                if view["status"] == "running" and not self._stale(view):
                    raise ApiError(HTTPStatus.CONFLICT, f"{run_id} is running; it checks its adoptions itself")
            elif view["status"] != "finished":
                raise ApiError(HTTPStatus.CONFLICT, f"{run_id} has not finished")
            cancel = self._cancels[run_id] = threading.Event()

            def work() -> None:
                try:
                    if kind == "holdout":
                        vh_extra: dict[str, Any] = {}
                        with contextlib.suppress(TypeError, ValueError):
                            target_fn = (
                                verify_holdout.side_effect
                                if callable(getattr(verify_holdout, "side_effect", None))
                                else verify_holdout
                            )
                            vh_params = inspect.signature(target_fn).parameters
                            if "settle_no_change" in vh_params:
                                vh_extra["settle_no_change"] = True
                        verify_holdout(
                            self.ledger_path,
                            run_id,
                            concurrency=concurrency,
                            cancel=cancel,
                            force=force,
                            **vh_extra,
                        )
                    elif kind == "adoptions":
                        check_adoptions(self.ledger_path, run_id, cancel=cancel)
                    else:
                        verify_sealed(
                            self.ledger_path,
                            run_id,
                            str(stage),
                            cancel=cancel,
                            allow_mixed_scope=allow_mixed_scope,
                        )
                except Exception as error:
                    err_type = type(error).__name__
                    err_msg = str(error)
                    err_text = f"verification failed: {err_type}: {err_msg}"
                    with self._state_lock:
                        self._errors[run_id] = err_text
                    with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                        ledger.append(
                            run_id,
                            "verify_failed",
                            {
                                "kind": str(kind),
                                "stage": str(stage) if stage else None,
                                "error_type": err_type,
                                "message": err_msg[:1000],
                                "error": err_text[:1000],
                            },
                        )
                finally:
                    should_rollover = False
                    cur_thread = threading.current_thread()
                    with self._jobs:
                        if kind == "holdout" and not self._closing.is_set():
                            self._rollover_threads.add(cur_thread)
                            self._rolling_over[run_id] = cur_thread
                            should_rollover = True
                        if self._verifying.get(run_id) is cur_thread:
                            self._verifying.pop(run_id, None)
                            self._cancels.pop(run_id, None)
                if should_rollover:
                    try:
                        self._maybe_trigger_rollover(run_id)
                    except Exception as error:
                        with self._state_lock:
                            self._errors[f"rollover:{run_id}"] = f"{type(error).__name__}: {error}"
                    finally:
                        with self._jobs:
                            if self._rolling_over.get(run_id) is cur_thread:
                                self._rolling_over.pop(run_id, None)
                            self._rollover_threads.discard(cur_thread)
                self._release_idle_model_workers_if_quiescent()

            with self._state_lock:
                self._errors.pop(run_id, None)
            thread = threading.Thread(target=work, name=f"verify {run_id}", daemon=True)
            self._verifying[run_id] = thread
            thread.start()
        return {"run_id": run_id, "verifying": stage if kind == "sealed" else kind}

    def _orphaned(self, item: dict[str, Any]) -> bool:
        """Says running, belongs to a run that is not live (here or in another live process), and started before
        this service did."""

        run_id = (item.get("context") or {}).get("evolution")
        if item.get("status") != "running" or not run_id or self._alive(run_id) or self._alive(run_id, verifying=True):
            return False
        with self._cache_lock:
            parent = self._evo_views.get(run_id)
        if parent is not None and parent.get("status") == "running" and not self._stale(parent):
            return False
        return datetime.fromisoformat(item["started_at"]) < self.started

    def episodes(
        self,
        *,
        evolution: str | None = None,
        status: str | None = None,
        generation: str | None = None,
        limit: str | None = None,
        offset: str | None = None,
        since_seq: str | None = None,
    ) -> list[dict[str, Any]]:
        """Episode summaries, newest first, served from the incremental ``last_seq`` read model.

        Supports filtering by ``evolution``, ``generation``, ``status``, cursor ``since_seq``,
        and pagination via ``offset`` + ``limit`` (omitted: full list, preserving existing contract).
        """

        if generation is not None and not (generation.isascii() and generation.isdigit()):
            raise ApiError(HTTPStatus.BAD_REQUEST, "generation must be a whole number")
        if generation is not None and not evolution:
            raise ApiError(HTTPStatus.BAD_REQUEST, "generation needs evolution: a generation belongs to one run")
        parsed_limit = parsed_offset = parsed_since = None
        for label, raw in (("limit", limit), ("offset", offset), ("since_seq", since_seq)):
            if raw is None or raw == "":
                continue
            if not (raw.isascii() and raw.isdigit()):
                raise ApiError(HTTPStatus.BAD_REQUEST, f"{label} must be a non-negative whole number")
            val = int(raw)
            if label == "limit":
                parsed_limit = val
            elif label == "offset":
                parsed_offset = val
            else:
                parsed_since = val
        gen_int = None if generation is None else int(generation)
        with Ledger(self.ledger_path) as ledger:
            self._sync_read_model(ledger)
        with self._cache_lock:
            ids = list(self._ep_by_evo.get(evolution, ())) if evolution else list(self._ep_order)
            raw_items: list[dict[str, Any]] = []
            for rid in reversed(ids):
                if parsed_since is not None and self._ep_last_seq.get(rid, 0) <= parsed_since:
                    continue
                item = self._ep_summaries.get(rid)
                if item is None:
                    continue
                if gen_int is not None and (item.get("context") or {}).get("generation") != gen_int:
                    continue
                if status and item.get("status") != status:
                    continue
                raw_items.append(item)
        if parsed_offset:
            raw_items = raw_items[parsed_offset:]
        if parsed_limit is not None:
            raw_items = raw_items[:parsed_limit]
        return [{**item, "orphaned": self._orphaned(item)} for item in raw_items]

    def events_stream(self, *, since: str | None = None):
        """Yield SSE frames whenever the ledger advances past ``since`` (or current ``last_seq``).

        Uses the shared ``_LedgerBroadcaster`` so N open browser tabs share a single lightweight watcher
        instead of opening N independent SQLite connections every second.
        """

        cursor: int | None = None
        if since is not None and since != "":
            if not (since.isascii() and since.isdigit()):
                raise ApiError(HTTPStatus.BAD_REQUEST, "since must be a non-negative whole number")
            cursor = int(since)
        epoch = self._broadcaster.epoch
        delta: list[Any] = []
        with Ledger(self.ledger_path) as ledger:
            file_key = ledger._file_key()
            latest, latest_hash = ledger.tip()
            reset_on_connect = cursor is not None and cursor > latest
            if cursor is None or reset_on_connect:
                cursor = latest
                cursor_hash = latest_hash
            elif latest > cursor:
                delta = ledger.events_since(cursor)
                if delta:
                    latest = delta[-1].seq
                    latest_hash = delta[-1].hash
                cursor_hash = latest_hash
            else:
                cursor_hash = latest_hash
        yield "sync", {"seq": latest, **({"reset": True} if reset_on_connect else {})}
        if delta:
            cursor = delta[-1].seq
            cursor_hash = delta[-1].hash
            yield "update", _sse_update_payload(delta)
        elif cursor < latest:
            # Ledger truncated between tip() and events_since(cursor); align with emitted sync baseline.
            cursor = latest
            cursor_hash = latest_hash

        self._broadcaster.subscribe(
            observed_epoch=epoch,
            observed_seq=cursor,
            observed_hash=cursor_hash,
            observed_file=file_key,
        )
        try:
            post_epoch = self._broadcaster.epoch
            with Ledger(self.ledger_path) as ledger:
                post_key = ledger._file_key()
                post_latest, post_hash = ledger.tip()
                post_reset = (
                    (file_key is not None and post_key != file_key)
                    or _chain_broken(ledger, cursor, cursor_hash, post_latest, post_hash)
                )
            if post_reset:
                cursor = post_latest
                epoch = post_epoch
                yield "sync", {"seq": cursor, "reset": True}
            last_ping = time.monotonic()
            while not self._closing.is_set():
                wait_for = max(0.2, SSE_KEEPALIVE_SECONDS - (time.monotonic() - last_ping))
                new_seq, new_epoch, payload, reset = self._broadcaster.wait_after(cursor, epoch, wait_for)
                if reset:
                    cursor = new_seq
                    epoch = new_epoch
                    yield "sync", {"seq": cursor, "reset": True}
                    last_ping = time.monotonic()
                    continue
                if new_seq > cursor:
                    if payload is None:
                        with Ledger(self.ledger_path) as ledger:
                            delta = ledger.events_since(cursor)
                        if not delta:
                            cursor = new_seq
                            continue
                        new_seq = delta[-1].seq
                        payload = _sse_update_payload(delta)
                    cursor = new_seq
                    yield "update", payload
                    last_ping = time.monotonic()
                    continue
                if time.monotonic() - last_ping >= SSE_KEEPALIVE_SECONDS:
                    yield None, None  # keepalive comment
                    last_ping = time.monotonic()
        finally:
            self._broadcaster.unsubscribe()

    def episode(self, episode_id: str) -> dict[str, Any]:
        from .episodes.history import fold_episode

        with Ledger(self.ledger_path) as ledger:
            events = ledger.events(episode_id)
            if not events or events[0].kind != "episode_started":
                raise ApiError(HTTPStatus.NOT_FOUND, f"no episode {episode_id}")
            self._sync_read_model(ledger)
        record = fold_episode(events)
        record["orphaned"] = self._orphaned(record)
        return record

    def episode_transcript(self, episode_id: str) -> dict[str, Any]:
        """The episode's sessions as steps (``episodes.transcripts``); none while it runs (its model calls are
        stored when it ends)."""

        from .episodes.transcripts import session_threads

        record = self.episode(episode_id)
        directory = str(((record.get("finished") or {}).get("trajectory") or {}).get("dir") or "")
        found = session_threads(Path(directory) / "llm_calls.jsonl.gz", [record.get("root") or ""]) if directory else []
        return {"episode": episode_id, "status": record["status"], "recorded": bool(found), "threads": found}

    def harness(self, ref: str) -> dict[str, Any]:
        from .harness import HarnessError, content_files, resolve
        from .harness.modules import modules_metadata_dicts

        if not _HARNESS_REF.fullmatch(ref):
            raise ApiError(HTTPStatus.BAD_REQUEST, "harness ref must be 'seed' or a stored hex digest")
        try:
            harness = resolve(ref)
        except HarnessError as error:
            raise ApiError(HTTPStatus.NOT_FOUND, str(error)) from None
        files = [path.as_posix() for path in content_files(harness.root)]
        texts = {name: (harness.root / name).read_text(encoding="utf-8") for name in HARNESS_TEXT
                 if (harness.root / name).is_file()}
        return {**harness.describe(), "files": files, "texts": texts, "modules": modules_metadata_dicts(harness.root)}

    def harness_diff(self, before: str, after: str) -> list[dict[str, Any]]:
        from .harness import HarnessError, diff, resolve

        if not _HARNESS_REF.fullmatch(before) or not _HARNESS_REF.fullmatch(after):
            raise ApiError(HTTPStatus.BAD_REQUEST, "harness ref must be 'seed' or a stored hex digest")
        try:
            return diff(resolve(before).root, resolve(after).root)
        except HarnessError as error:
            raise ApiError(HTTPStatus.NOT_FOUND, str(error)) from None

    def model_check(self, body: dict[str, Any]) -> dict[str, Any]:
        """Can this model run now? Route, model and key, then one tiny request (successful checks cached 10 min)."""

        from .episodes import providers
        from .episodes.gateway import get_model_health

        ref = str(body.get("model") or "").strip()
        quota_probe = _flag(body.get("quota_probe")) if body.get("quota_probe") not in (None, "") else False
        refresh = _flag(body.get("refresh")) if body.get("refresh") not in (None, "") else False
        health_hook = get_model_health(ref) if ref else None
        active_quota_outage = bool(health_hook is not None and getattr(health_hook, "quota_exhausted", False))
        if active_quota_outage:
            quota_probe = True
            refresh = True
        if not quota_probe and not refresh:
            with self._state_lock:
                cached = self._model_checks.get(ref)
            if cached is not None and time.monotonic() - cached[0] < MODEL_CHECK_SECONDS:
                return cached[1]
        try:
            canonical = providers.check(ref)
            if not quota_probe:
                canon_health = get_model_health(canonical)
                if canon_health is not None and getattr(canon_health, "quota_exhausted", False):
                    quota_probe = True
            if quota_probe:
                state, detail = providers.answers(canonical, quota_probe=True)
                is_q = providers.is_quota_exhausted_error(None, detail)
                result = {
                    "model": canonical,
                    "ok": state == "ok",
                    "status": state,
                    "note": detail,
                    "quota_exhausted": bool(is_q),
                }
            else:
                note = providers.probe(canonical)
                is_q = providers.is_quota_exhausted_error(None, note)
                result = {
                    "model": canonical,
                    "ok": True,
                    "note": note,
                    **({"quota_exhausted": True} if is_q else {}),
                }
        except providers.ModelError as error:
            return {"model": ref, "ok": False, "error": str(error)}
        if not quota_probe and result.get("note") == "ok":
            with self._state_lock:
                self._model_checks[ref] = (time.monotonic(), result)
        return result

    def model_benchmark(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run multi-probe sequential + concurrent stability benchmark across candidate model routes."""

        from .episodes import providers

        raw_models = body.get("models")
        if not isinstance(raw_models, list):
            raise ApiError(HTTPStatus.BAD_REQUEST, "models must be a list of <provider>/<model> strings")
        cleaned = [str(item).strip() for item in raw_models if str(item).strip()]
        if not 1 <= len(cleaned) <= 6:
            raise ApiError(HTTPStatus.BAD_REQUEST, "benchmark needs 1 to 6 model references")
        try:
            probes = max(1, min(12, _int(body["probes"]) if body.get("probes") is not None else 6))
            concurrency = max(1, min(6, _int(body["concurrency"]) if body.get("concurrency") is not None else 3))
            timeout = max(5.0, min(60.0, _float(body["timeout"]) if body.get("timeout") is not None else 25.0))
            context_chars = max(0, min(16_000, _int(body["context_chars"]) if body.get("context_chars") is not None
                                       else 4000))
        except (TypeError, ValueError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None

        def _one_call(target: str) -> dict[str, Any]:
            began = time.monotonic()
            kwargs = {"timeout": timeout}
            if context_chars > 0:
                kwargs["context_chars"] = context_chars
            try:
                state, detail = providers.answers(target, **kwargs)
            except TypeError:
                state, detail = providers.answers(target, timeout=timeout)
            return {"status": state, "detail": detail, "seconds": round(time.monotonic() - began, 3)}

        rows: list[dict[str, Any]] = []
        for raw in cleaned:
            try:
                target = providers.check(raw)
            except providers.ModelError as problem:
                rows.append({
                    "model": raw,
                    "runnable": False,
                    "total": 0,
                    "ok": 0,
                    "success_rate": 0.0,
                    "median_seconds": None,
                    "p90_seconds": None,
                    "max_seconds": None,
                    "errors": [str(problem)],
                })
                continue
            seq_count = min(2, probes)
            calls = [_one_call(target) for _ in range(seq_count)]
            rest = probes - seq_count
            if rest > 0:
                with ThreadPoolExecutor(max_workers=min(concurrency, rest)) as pool:
                    calls.extend(pool.map(_one_call, [target] * rest))
            ok_times = [item["seconds"] for item in calls if item["status"] == "ok"]
            all_times = sorted(item["seconds"] for item in calls)
            p90 = all_times[max(0, int(len(all_times) * 0.9) - 1)] if all_times else None
            errors = [f"{item['status']}: {item['detail']}" for item in calls if item["status"] != "ok"]
            rows.append({
                "model": target,
                "runnable": True,
                "total": len(calls),
                "ok": len(ok_times),
                "success_rate": round(len(ok_times) / len(calls), 4),
                "median_seconds": round(statistics.median(ok_times), 3) if ok_times else None,
                "p90_seconds": round(p90, 3) if p90 is not None else None,
                "max_seconds": round(max(all_times), 3) if all_times else None,
                "errors": errors[:5],
            })

        viable = [row for row in rows if row["ok"] > 0]
        recommended = (
            max(
                viable,
                key=lambda row: (
                    row["success_rate"],
                    -(row["p90_seconds"] if row["p90_seconds"] is not None else 1e9),
                    -(row["median_seconds"] if row["median_seconds"] is not None else 1e9),
                ),
            )["model"]
            if viable
            else None
        )
        return {"probes": probes, "concurrency": concurrency, "results": rows, "recommended": recommended}

    def model_tools(self) -> dict[str, Any]:
        """Refresh hardware, ``model-python`` runtime, and open-source predictive model capabilities."""

        from .episodes.models import invalidate_capability_cache, probe_capabilities

        with self._state_lock:
            self._model_tool_checks.clear()
        invalidate_capability_cache()
        return {
            **probe_capabilities(refresh=True),
            "acquired_resources": _acquired_resources_payload(),
        }

    def model_tool_check(self, body: dict[str, Any]) -> dict[str, Any]:
        """Smoke-check one predictive model tool or trainer (successful checks cached 10 min)."""

        from .episodes.models import VALID_MODEL_DEVICES, check_model_tool

        model_id = str(body.get("model_id") or "").strip()
        if not model_id:
            raise ApiError(HTTPStatus.BAD_REQUEST, "model_id is required")
        raw_device = body.get("device")
        device = str(raw_device).strip().lower() if raw_device not in (None, "") else "auto"
        if device not in VALID_MODEL_DEVICES:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"device must be one of {', '.join(VALID_MODEL_DEVICES)}")
        refresh = _flag(body.get("refresh")) if body.get("refresh") not in (None, "") else False
        cache_key = (model_id, device)
        if not refresh:
            with self._state_lock:
                cached = self._model_tool_checks.get(cache_key)
            if cached is not None and time.monotonic() - cached[0] < MODEL_CHECK_SECONDS:
                return {**cached[1], "cached": True}
        result = check_model_tool(model_id, device=device, use_cache=not refresh)
        if result.get("ok"):
            with self._state_lock:
                self._model_tool_checks[cache_key] = (time.monotonic(), dict(result))
        return result

    def _release_idle_model_workers_if_quiescent(self) -> dict[str, Any]:
        """Recycle idle GPU/CPU model broker workers when no evolution/verification jobs are active."""

        with self._jobs:
            if (
                self._closing.is_set()
                or self._threads
                or self._verifying
                or self._starting
                or self._rollover_threads
                or self._rolling_over
            ):
                return {"released": False, "reason": "service_busy"}
        try:
            from .episodes.models import has_active_model_broker_sessions, recycle_global_broker_workers

            if has_active_model_broker_sessions():
                return {"released": False, "reason": "active_broker_sessions"}
            stats = recycle_global_broker_workers()
            return {"released": True, **stats}
        except Exception as exc:
            return {"released": False, "reason": f"{type(exc).__name__}: {exc}"}

    def release_idle_models(self) -> dict[str, Any]:
        """Release idle resident/sandbox model workers (freeing GPU VRAM) when the service is quiescent."""

        return self._release_idle_model_workers_if_quiescent()

    def model_artifacts(self) -> list[dict[str, Any]]:
        """List stored standalone model artifact manifests (newest first)."""

        from .episodes.models import list_artifacts

        return list_artifacts()

    def model_artifact_detail(self, digest: str) -> dict[str, Any]:
        """Return one standalone model artifact manifest (with verified read-only trainer source), or 404."""

        from .episodes.models import TRAINER_SOURCE_FILENAME, ArtifactError, ArtifactStore

        store = ArtifactStore()
        manifest = store.get(digest)
        if manifest is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"no model artifact {digest}")
        out = dict(manifest)
        art_dir: Path | None = None
        with contextlib.suppress(ArtifactError):
            art_dir = store.artifact_dir(digest)
        has_ts_meta = out.get("trainer_source_file") is not None or out.get("trainer_source_sha256") is not None
        ts_path = (art_dir / TRAINER_SOURCE_FILENAME) if art_dir is not None else None
        has_ts_file = bool(ts_path is not None and (ts_path.exists() or ts_path.is_symlink()))
        if has_ts_meta or has_ts_file:
            try:
                src = store.read_trainer_source(digest, require_prefix_stage=False)
                if src is not None:
                    max_chars = 200_000
                    if len(src) > max_chars:
                        out["trainer_source"] = src[:max_chars]
                        out["trainer_source_truncated"] = True
                    else:
                        out["trainer_source"] = src
                elif has_ts_file:
                    out["trainer_source_error"] = (
                        f"artifact {digest[:12]}: unexpected {TRAINER_SOURCE_FILENAME} not declared in manifest"
                    )
            except (ArtifactError, OSError) as exc:
                out["trainer_source_error"] = str(exc)
        return out

    def expert(self) -> dict[str, Any]:
        from .episodes import expert

        with Ledger(self.ledger_path) as ledger:
            return {"questions": expert.questions(ledger), "notes": expert.notes(ledger)}

    def expert_answer(self, body: dict[str, Any]) -> dict[str, Any]:
        from .episodes import expert

        with Ledger(self.ledger_path) as ledger:
            try:
                return expert.answer(ledger, str(body.get("question", "")), str(body.get("text", "")),
                                     by=str(body.get("by", "")))
            except KeyError as error:
                raise ApiError(HTTPStatus.NOT_FOUND, str(error.args[0])) from None

    def expert_note(self, body: dict[str, Any]) -> dict[str, Any]:
        from .episodes import expert

        with Ledger(self.ledger_path) as ledger:
            return expert.add_note(ledger, str(body.get("scope", "")), str(body.get("text", "")),
                                   by=str(body.get("by", "")))

    # ---- training data -----------------------------------------------------------------------------------------

    def _exports_root(self) -> Path:
        return self.ledger_path.parent / "exports"

    def exports(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with self._jobs:
            export_threads = sorted(self._exporting.items(), reverse=True)
        with self._state_lock:
            errors = dict(self._errors)
        for export_id, thread in export_threads:
            if thread.is_alive():
                items.append({"id": export_id, "path": str(self._exports_root() / export_id), "running": True})
            elif export_id in errors:
                items.append({"id": export_id, "running": False, "error": errors[export_id]})
        for manifest in sorted(self._exports_root().glob("*/manifest.json"), reverse=True):
            try:
                body = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            files = {path.name: path.stat().st_size for path in sorted(manifest.parent.glob("*.jsonl"))}
            items.append({"id": manifest.parent.name, "path": str(manifest.parent), "running": False, **body,
                          "files": files})
        return items

    def start_export(self, body: dict[str, Any]) -> dict[str, Any]:
        from .episodes.export import export
        from .task.suite import suite_spec

        try:
            min_score = None if body.get("min_score") is None else _float(body["min_score"])
            margin = _float(body["margin"]) if body.get("margin") is not None else 0.02
            if margin < 0:
                raise ValueError("margin must be non-negative")
            holdout_of = body.get("holdout_of") or []
            if not isinstance(holdout_of, list) or not all(isinstance(item, str) for item in holdout_of):
                raise TypeError("holdout_of must be a list of suite ids")
            for suite in holdout_of:
                suite_spec(suite)  # an unknown suite fails here, not in the export thread
            options = {
                "min_score": min_score,
                "include_failed": _flag(body["include_failed"]) if body.get("include_failed") is not None else False,
                "evolver": _flag(body["evolver"]) if body.get("evolver") is not None else True,
                "margin": margin,
                "cross_prompt": _flag(body["cross_prompt"]) if body.get("cross_prompt") is not None else False,
                "holdout_of": holdout_of,
            }
        except (TypeError, ValueError, KeyError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
        with self._jobs:
            if self._closing.is_set():
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            if any(thread.is_alive() for thread in self._exporting.values()):
                raise ApiError(HTTPStatus.CONFLICT, "an export is already running")
            export_id = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = self._exports_root() / export_id
            suffix = 1
            while target.exists() or target.name in self._exporting:
                suffix += 1
                target = self._exports_root() / f"{export_id}-{suffix}"
            export_id = target.name

            def work() -> None:
                failed = False
                try:
                    export(self.ledger_path, target, **options)
                except Exception as error:
                    failed = True
                    with self._state_lock:
                        self._errors[export_id] = f"{type(error).__name__}: {error}"
                finally:
                    if not failed:
                        with self._jobs:
                            if self._exporting.get(export_id) is threading.current_thread():
                                self._exporting.pop(export_id, None)

            thread = threading.Thread(target=work, name=f"export {export_id}", daemon=True)
            self._exporting[export_id] = thread
            thread.start()
        return {"id": export_id, "path": str(target)}

    def export_detail(self, export_id: str) -> dict[str, Any]:
        directory = self._exports_root() / export_id
        if not EXPORT_ID.match(export_id) or not (directory / "manifest.json").is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, f"no export {export_id}")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))

        def first(name: str) -> dict[str, Any] | None:
            path = directory / name
            if not path.is_file():
                return None
            with path.open(encoding="utf-8") as stream:
                line = stream.readline()
            return json.loads(line) if line.strip() else None

        def brief(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for message in messages[:PREVIEW_MESSAGES]:
                content = message.get("content")
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                out.append({"role": message.get("role"), "chars": len(text or ""), "text": (text or "")[:PREVIEW_CHARS],
                            "reasoning_chars": len(message.get("reasoning_content") or ""),
                            "tool_calls": [call.get("function", {}).get("name") for call in
                                           message.get("tool_calls") or []]})
            return out

        sft, pair = first("sft.jsonl"), first("preferences.jsonl")
        return {
            "id": export_id, "path": str(directory), **manifest,
            "files": {path.name: path.stat().st_size for path in sorted(directory.glob("*.jsonl"))},
            "sft_preview": {"id": sft["id"], "meta": sft["meta"], "messages": len(sft["messages"]),
                            "tools": len(sft.get("tools") or []), "head": brief(sft["messages"])} if sft else None,
            "preference_preview": {"id": pair["id"], "meta": pair["meta"], "prompt": len(pair["prompt"]),
                                   "chosen": len(pair["chosen"]), "rejected": len(pair["rejected"])}
            if pair else None,
        }

    def _append_shutdown_failed_cas(
        self,
        run_id: str,
        *,
        error: str,
        reason: str | None,
        evolution: Any | None = None,
    ) -> bool:
        """Append ``evolve_failed`` under ``RunWriterLease`` CAS only if the run is not already terminal.

        Never overwrites an already-terminal ``finished``, ``stopped`` (e.g. ``reason="user"``), or
        ``failed`` state recorded by the run thread right before shutdown timeout.
        """

        from .evolution import fold as fold_evolution

        payload = {
            "error": str(error),
            "stopped": True,
            "reason": reason or "shutdown",
        }

        def _is_terminal(events: Sequence[Any]) -> bool:
            if not events or events[0].kind != "evolve_started":
                return True
            return fold_evolution(events)["status"] in ("finished", "stopped", "failed")

        lease_lock = getattr(evolution, "_lease_lock", None) if evolution is not None else None
        active_lease = getattr(evolution, "_writer_lease", None) if evolution is not None else None
        if active_lease is not None and getattr(active_lease, "active", False) and active_lease.run_id == run_id:
            try:
                with lease_lock if lease_lock is not None else contextlib.nullcontext():
                    lease_now = getattr(evolution, "_writer_lease", None)
                    if lease_now is not None and lease_now.active and lease_now.run_id == run_id:
                        with Ledger(self.ledger_path) as ledger:
                            events = ledger.events(run_id)
                            if _is_terminal(events):
                                return False
                        lease_now.sync_tip()
                        with Ledger(self.ledger_path) as ledger:
                            if _is_terminal(ledger.events(run_id)):
                                return False
                        lease_now.append("evolve_failed", payload)
                        return True
            except LedgerConflict:
                return False

        try:
            with Ledger(self.ledger_path) as ledger:
                events = ledger.events(run_id)
                if _is_terminal(events):
                    return False
                tip_seq = events[-1].seq
                with ledger.writer_lease(run_id, after=tip_seq) as lease:
                    events_now = ledger.events(run_id)
                    if _is_terminal(events_now):
                        return False
                    lease.append("evolve_failed", payload)
                    return True
        except LedgerConflict:
            return False

    def close(self, timeout: float = 30.0) -> bool:
        """Stop everything this service runs; True when every thread ended in time.

        Evolution runs end as stopped (resumable), holdout episodes as interrupted, a sealed verification
        keeps the tasks it finished. A run whose thread is still busy at the deadline is recorded as stopped
        under ``RunWriterLease`` CAS only if it has not already reached a terminal state.
        """

        self._closing.set()
        self._broadcaster.wake()
        deadline = time.monotonic() + timeout
        joined_threads: dict[str, threading.Thread] = {}
        evolutions: dict[str, Any] = {}
        while True:
            with self._jobs:
                stops, cancels = list(self._stops.values()), list(self._cancels.values())
                cur_evolutions = dict(self._evolutions)
                cur_threads: dict[str, threading.Thread] = {
                    **self._threads,
                    **{f"verify {key}": value for key, value in self._verifying.items()},
                    **{f"export {key}": value for key, value in self._exporting.items()},
                    **{f"rollover {id(t)}": t for t in self._rollover_threads},
                }
            evolutions.update(cur_evolutions)
            for evolution in cur_evolutions.values():  # a shutdown, not a person: the run may resume by itself
                if evolution.stop_reason is None:
                    evolution.stop_reason = "shutdown"
            for event in stops:
                event.set()
            for evolution in cur_evolutions.values():
                evolution.cancel.set()
            for event in cancels:
                event.set()
            joined_threads.update(cur_threads)
            pending = [t for t in cur_threads.values() if t.is_alive()]
            if not pending or time.monotonic() >= deadline:
                break
            for thread in pending:
                thread.join(max(0.0, deadline - time.monotonic()))
        with self._starting_done:
            while self._starting:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._starting_done.wait(remaining)
            still_starting = bool(self._starting)
        busy = [run_id for run_id, thread in joined_threads.items() if thread.is_alive()]
        if busy:
            for run_id in busy:
                if run_id in evolutions:
                    self._append_shutdown_failed_cas(
                        run_id,
                        error="the service stopped while a step was still running",
                        reason=evolutions[run_id].stop_reason,
                        evolution=evolutions[run_id],
                    )
        try:
            from .episodes.models import shutdown_model_broker

            shutdown_model_broker()
        except Exception:
            pass
        return not busy and not still_starting

    def _run_view(self, ledger: Ledger, run_id: str) -> dict[str, Any]:
        events = ledger.events(run_id)
        with self._jobs:
            thread = self._threads.get(run_id)
            alive = thread is not None and thread.is_alive()
        with self._state_lock:
            recorded_error = self._errors.get(run_id)
        if not events:
            if thread is None and recorded_error is None:
                raise ApiError(HTTPStatus.NOT_FOUND, f"no run {run_id}")
            status = "starting" if alive else "failed"
            return {"run_id": run_id, "status": status, "active": alive, "error": recorded_error,
                    "generations": [], "sealed": []}
        view = fold(events)
        view["active"] = alive
        view["updated_at"] = events[-1].at
        return view

    def runs(self) -> list[dict[str, Any]]:
        with Ledger(self.ledger_path) as ledger:
            views = [self._run_view(ledger, run_id) for run_id in ledger.runs(first="run_started")]
        summaries = []
        for view in reversed(views):
            result = view.get("result")
            proposer = view.get("proposer") or {}
            summaries.append({
                "run_id": view["run_id"],
                "task_id": view.get("task_id"),
                "label": view.get("label", ""),
                "status": view["status"],
                "active": view["active"],
                "error": (view.get("error") or "")[:300] or None,
                "started_at": view.get("started_at"),
                "finished_at": view.get("finished_at"),
                "updated_at": view.get("updated_at"),
                "proposer": {"name": proposer.get("name"), "model": (proposer.get("options") or {}).get("model")},
                "result": {key: result.get(key) for key in ("seed_score", "incumbent_score", "promotions",
                                                            "seconds")} if result else None,
                "generations": (view.get("config") or {}).get("generations"),
                "generations_done": len(view["generations"]),
                "generations_finished": sum(1 for item in view["generations"] if "incumbent_after" in item),
                "sealed": [item["stage"] for item in view["sealed"]],
            })
        return summaries

    def run(self, run_id: str) -> dict[str, Any]:
        with Ledger(self.ledger_path) as ledger:
            view = self._run_view(ledger, run_id)
            if view["status"] == "finished":
                try:
                    view["sealing"] = self._sealing(ledger, view)
                except (OSError, KeyError, ValueError) as error:  # e.g. the data are not available here
                    view["sealing"] = {"error": f"{type(error).__name__}: {error}"}
            return view

    def _sealing(self, ledger: Ledger, view: dict[str, Any]) -> dict[str, Any]:
        """Per sealed stage: has the final method been evaluated in any run of this ledger, and with what result.

        Exposures belong to the method and the data, not to a run, so a second run that ends with the same
        method shows the first run's result and cannot evaluate again.
        """

        bench = self.bench(view["task_id"])
        genome = bench.genome(view["result"]["incumbent"])
        claimed = {item["key"]: item for item in ledger.exposures(method=genome.digest)}
        sealing: dict[str, Any] = {"method": genome.digest}
        for stage in SEALED_ORDER:
            exposure = claimed.get(exposure_key(bench, genome, stage))
            entry: dict[str, Any] = {"evaluated": exposure is not None}
            if exposure is not None:
                reports = view["sealed"] if exposure["run_id"] == view["run_id"] else [
                    event.body for event in ledger.events(exposure["run_id"], kind="sealed_evaluated")]
                entry |= {
                    "run_id": exposure["run_id"],
                    "at": exposure["at"],
                    "report": next((item for item in reports
                                    if item["stage"] == stage and item["digest"] == genome.digest), None),
                }
            sealing[stage] = entry
        return sealing

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            bench = self.bench(str(body["task"]))
            genome = body.get("genome")
            seed = bench.genome(genome) if genome else bench.preset(str(body.get("preset", "")))
            config = RunConfig(
                generations=_int(body["generations"]) if body.get("generations") is not None else 3,
                candidates=_int(body["candidates"]) if body.get("candidates") is not None else 4,
                seed=_int(body["seed"]) if body.get("seed") is not None else 0,
                max_step=_float(body["max_step"]) if body.get("max_step") is not None else 0.15,
                max_changes=_int(body["max_changes"]) if body.get("max_changes") is not None else 3,
            )
            proposer = make_proposer(str(body.get("proposer", "sweep")), body.get("options") or {})
        except (KeyError, TypeError, ValueError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(error).__name__}: {error}") from None
        run_id = f"run:{uuid.uuid4().hex[:12]}"
        stop = threading.Event()

        def work() -> None:
            try:
                with Ledger(self.ledger_path) as ledger:
                    Arena(bench, ledger, config, proposer).run(seed, run_id=run_id, label=str(body.get("label", "")),
                                                               stop=stop.is_set)
            except RunStopped:
                pass
            except Exception as error:  # logged as run_failed by the arena once the run has started
                with self._state_lock:
                    self._errors[run_id] = f"{type(error).__name__}: {error}"
            finally:
                with self._jobs:
                    if self._threads.get(run_id) is threading.current_thread():
                        self._threads.pop(run_id, None)
                        self._stops.pop(run_id, None)

        with self._jobs:
            if self._closing.is_set():
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "the service is shutting down")
            thread = threading.Thread(target=work, name=run_id, daemon=True)
            self._stops[run_id] = stop
            self._threads[run_id] = thread
            thread.start()
        return {"run_id": run_id}

    def stop(self, run_id: str) -> dict[str, Any]:
        with self._jobs:
            stop_event = self._stops.get(run_id)
            if stop_event is None:
                raise ApiError(HTTPStatus.NOT_FOUND, f"{run_id} is not running in this service")
            evolution = self._evolutions.get(run_id)
            if evolution is not None:
                evolution.stop_reason = "user"
            stop_event.set()
        return {"run_id": run_id, "stopping": True}

    def _finished(self, run_id: str) -> tuple[dict[str, Any], Bench]:
        view = self.run(run_id)
        if view["status"] != "finished" or "task_id" not in view:
            raise ApiError(HTTPStatus.CONFLICT, f"{run_id} has not finished")
        return view, self.bench(view["task_id"])

    def seal(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        stage = str(body.get("stage"))
        view, bench = self._finished(run_id)
        genome = bench.genome(view["result"]["incumbent"])
        with Ledger(self.ledger_path) as ledger:
            try:
                return seal(bench, ledger, genome, stage, run_id=run_id)
            except (PermissionError, ValueError) as error:
                raise ApiError(HTTPStatus.CONFLICT, str(error)) from None

    def cells(self, run_id: str) -> dict[str, Any]:
        view = self.run(run_id)
        if "task_id" not in view or "seed" not in view:
            raise ApiError(HTTPStatus.CONFLICT, f"{run_id} has not started yet")
        bench = self.bench(view["task_id"])
        methods = {"seed": bench.genome(view["seed"])}
        if view.get("result"):
            methods["final"] = bench.genome(view["result"]["incumbent"])
        return {
            name: {stage: {"score": (evaluation := bench.evaluate(genome, stage)).score(),
                           "cells": evaluation.cells()}
                   for stage in ("model_selection", "calibration_uq")}
            for name, genome in methods.items()
        }

    def report(self, run_id: str) -> str:
        view = self.run(run_id)
        return render_run(view, self.bench(view["task_id"]) if view.get("result") and "task_id" in view else None)


def _handler(service: Service) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ecogym"

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            return None

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: Any) -> None:
            self._send(status, json.dumps(jsonable(value), ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _send_sse(self, stream: Any) -> None:
            try:
                first_event = next(stream, None)  # raises ApiError before headers if query params are invalid
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.close_connection = True
                try:
                    items = [] if first_event is None else [first_event]
                    for event_name, payload in items:
                        self._write_sse(event_name, payload)
                    for event_name, payload in stream:
                        self._write_sse(event_name, payload)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            finally:
                with contextlib.suppress(Exception):
                    stream.close()

        def _write_sse(self, event_name: str | None, payload: Any) -> None:
            if event_name is None:
                self.wfile.write(b": keepalive\n\n")
            else:
                text = json.dumps(jsonable(payload), ensure_ascii=False)
                self.wfile.write(f"event: {event_name}\ndata: {text}\n\n".encode())
            self.wfile.flush()

        def _authorized(self) -> bool:
            if service.token is None:
                host = (self.headers.get("Host") or "").strip().lower()
                if host:
                    hostname = host.split("]", 1)[0] + "]" if host.startswith("[") else host.split(":", 1)[0]
                    if hostname not in _LOOPBACK_HOSTS:
                        return False
                return True
            given = (self.headers.get("Authorization") or "").encode("utf-8", "replace")
            return hmac.compare_digest(given, f"Bearer {service.token}".encode())

        def _body(self) -> dict[str, Any]:
            """A POST's JSON object; checked before any route runs."""

            if self.headers.get("X-Ecogym") != "1":
                raise ApiError(HTTPStatus.FORBIDDEN, "POST requests need the X-Ecogym: 1 header")
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len not in (None, "") else 0
            except ValueError:
                raise ApiError(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from None
            if length < 0:
                raise ApiError(HTTPStatus.BAD_REQUEST, "negative Content-Length")
            if self.headers.get("Transfer-Encoding") or length > MAX_BODY:
                self.close_connection = True  # the body stays unread; it must not be parsed as a request
                if length > MAX_BODY:
                    raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
                raise ApiError(HTTPStatus.LENGTH_REQUIRED, "POST bodies need a Content-Length")
            raw = self.rfile.read(length) if length else b""
            if len(raw) != length:
                self.close_connection = True
                raise ApiError(HTTPStatus.BAD_REQUEST, "truncated request body")
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ApiError(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
            return body

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            try:
                if method == "GET" and url.path == "/":
                    return self._send(200, resources.files("ecogym.web").joinpath("index.html").read_bytes(), HTML)
                if not url.path.startswith("/api/"):
                    raise ApiError(HTTPStatus.NOT_FOUND, "not found")
                if not self._authorized():
                    raise ApiError(HTTPStatus.UNAUTHORIZED, "missing or wrong token")
                body = self._body() if method == "POST" else {}
                parts = [unquote(part) for part in url.path.removeprefix("/api/").split("/") if part]
                for route in ROUTES:
                    args = route.match(method, parts)
                    if args is None:
                        continue
                    query = parse_qs(url.query)
                    answer = getattr(service, route.handler)(
                        *args, *([body] if route.body else []),
                        **{name: (query.get(name) or [None])[0] for name in route.query})
                    if route.sse:
                        return self._send_sse(answer)
                    if route.html:
                        return self._send(route.status, answer.encode("utf-8"), HTML)
                    return self._json(route.status, answer)
                raise ApiError(HTTPStatus.NOT_FOUND, f"no route {method} {url.path}")
            except ApiError as error:
                self._json(error.status, {"error": str(error)})
            except (json.JSONDecodeError, KeyError, ValueError) as error:
                self._json(400, {"error": f"{type(error).__name__}: {error}"})
            except (BrokenPipeError, ConnectionResetError):
                raise  # the client went away; the server drops it quietly
            except Exception as error:  # anything else (e.g. missing data files) still gets an answer
                traceback.print_exc()
                self._json(500, {"error": f"{type(error).__name__}: {error}"})

        def do_GET(self) -> None:
            self._route("GET")

        def do_POST(self) -> None:
            self._route("POST")

    return Handler


class _Server(ThreadingHTTPServer):
    """A browser that leaves before its answer is written is normal (the proxy then drops the request)."""

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


def make_server(service: Service, host: str = "127.0.0.1", port: int = 8850) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1") and not service.token:
        raise ValueError("binding beyond loopback needs --token")
    return _Server((host, port), _handler(service))


__all__ = ["ROUTES", "ApiError", "Route", "Service", "make_server"]
