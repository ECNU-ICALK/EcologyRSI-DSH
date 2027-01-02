#!/usr/bin/env python3
"""Automated deterministic source release, Colab notebook sync, and core-purity verifier.

Usage:
  python scripts/build_colab_release.py --release v37
  python scripts/build_colab_release.py --check
"""

from __future__ import annotations

import argparse
import ast
import copy
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_bootstrap_max_steps_from_core() -> int:
    """Derive Colab default ``bootstrap_max_steps`` directly from ``EvolveConfig`` SSoT."""

    try:
        src_dir = str(REPO_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from ecogym.evolution.loop import EvolveConfig

        for fld in fields(EvolveConfig):
            if fld.name == "bootstrap_max_steps":
                return max(2, int(fld.default))
    except Exception:
        pass
    return 3


DEFAULT_RELEASE = "v47"
MODE_A_TEMPLATE = "colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_TEMPLATE = "colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
SRC_TARBALL_REL = "dist/ecogym-src-v16-final.tar.gz"
DEFAULT_NOTEBOOKS_DIR_REL = f"dist/{DEFAULT_RELEASE}_notebooks"
V31_NOTEBOOKS_DIR_REL = "dist/v31_notebooks"

# Minimal reproducible build inputs needed for `uv pip install -e /opt/ecogym/repo` in Colab.
TARBALL_TOP_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    "MANIFEST.in",
    "LICENSE",
    "NOTICE",
)
TARBALL_TOP_DIRS: tuple[str, ...] = ("src",)

DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS = _default_bootstrap_max_steps_from_core()
MIN_COLAB_BOOTSTRAP_MAX_STEPS = 2

EXPECTED_SRC_SHA_RE = re.compile(r'^(EXPECTED_SRC_SHA\s*=\s*")([0-9a-fA-F]*)(")$', re.MULTILINE)
EXPECTED_GIT_COMMIT_RE = re.compile(r'^(EXPECTED_GIT_COMMIT\s*=\s*")([^"]*)(")$', re.MULTILINE)
EXPECTED_RELEASE_TAG_RE = re.compile(r'^(EXPECTED_RELEASE_TAG\s*=\s*")([^"]*)(")$', re.MULTILINE)
CELL4_BANNER_COMMENT_RE = re.compile(
    r"^(#\s*(?:【|Domain-specific\s+)?)V\d+(\s+(?:全5域|Mode [AB]))",
    re.MULTILINE,
)
STALE_CELL4_RELEASE_RE = re.compile(r"Colab(?:\s+Pro\+)?\s+V\d+\s+")
DRIVE_PERSIST_ASSIGN_RE = re.compile(
    r'^(DRIVE_PERSIST_DIR\s*=\s*Path\("/content/drive/MyDrive/EcologyRSI_Colab_Persist/)([^"]+)("\))$',
    re.MULTILINE,
)
TARGET_EVOS_RE = re.compile(r"(TARGET_EVOS\s*=\s*\[\n)(.*?)(\n\])", re.DOTALL)

CORE_PURITY_DOMAIN_DIRS: tuple[str, ...] = (
    "src/ecogym/protocol",
    "src/ecogym/evaluation",
    "src/ecogym/episodes",
    "src/ecogym/evolution",
)
CORE_PURITY_EXTRA_FILES: tuple[str, ...] = (
    "src/ecogym/harness/seed/template/ecotk/models.py",
    "src/ecogym/harness/modules.py",
)

# Catalog of optional dynamic external-framework adapters (explicitly allowed to name adapter packages).
EXT_LIB_ALLOWLIST_REL: frozenset[str] = frozenset({
    "src/ecogym/episodes/models/catalog.py",
})

FORBIDDEN_DOMAIN_TERMS: tuple[str, ...] = (
    "NEON_",
    "chlorophyll",
    "greenhouse",
    "microcosm",
    "bioreactor",
    "hydrology",
    "aquatics",
    "co2_concentration",
    "vpd_kpa",
    "water_temperature",
    "dissolved_oxygen",
    "Digilog",
    "Croperators",
    "iGrow",
    "DeepGreens",
    "Automatoes",
)

FORBIDDEN_EXT_LIB_TERMS: tuple[str, ...] = (
    "neuralforecast",
    "pygam",
    "gluonts",
    "darts",
    "prophet",
)

_RELEASE_BANNER_SUMMARY = (
    "基于第五轮双账号 4 路 V46 实时实跑法医审计完成 V47 全部 13 项根因闭环"
    "（WS-A..WS-E + 跨工作流接缝 + 对抗验真）——"
    "【Mode B GPU 调度、异常分离计时与掩码批推理】"
    "`broker.py`/`worker_main.py`/`judge.py` 将 `_FairSlotQueue` 升级为需求驱动预留"
    "（无高优流量释放满槽、分块边界即时让位，`V47-RC-1`）；"
    "全部槽位/预热锁/异常与熔断出口必回传分离 `warmup_wait_seconds` "
    "防等待误计 `model_tool_seconds`（`V47-RC-2`）；"
    "Chronos-2/3 与 TiRex-2 按规范因果掩码分桶走多变量/跨目标打包批推理"
    "（含无 FP32 重载污染回退守卫），消除逐目标掩码 3× 串行降速并守恒 `0.0` 泄漏与 `INV-1`（`V47-RC-11`）；"
    "【网关并发分桶、Discovery 合并与回合 GPU 延寿/畸形恢复】"
    "`discovery.py`/`gateway.py` 全量合并 Discovery+Builder 限速/流式/GPU 补偿并"
    "守恒 `600/900/1200` 解耦包络（`V47-RC-4`），`_THROUGHPUT_TRACKERS` 按活跃并发档位分桶"
    "并以稳态中位数确认隔离进化器与回合波次（`V47-RC-7`）；"
    "`agent.py`/`runner.py`/`tools.py` 为 Mode B 回合新增有界解耦 GPU 死线延寿"
    "（`min(0.40*base, 900s)`，`V47-RC-5`）、对瞬态 `MALFORMED_RESPONSE` 截断 JSON 提供 `≤2` 次"
    "原地续跑恢复并对全部 `_INFRA_INVALID_STATUSES` 跳过无效隐藏裁判（`V47-RC-10`）；"
    "【分车道接力齐平、冷启动专席、ZVP 归因与进化器校准】"
    "`loop.py`/`relay.py`/`evolver.py` 在混合车道中和 `feas_dom` 词典序不对称并贯通全额 "
    "`1.0 * incumbent_voi_offset`（保留纯文档反加成与快通保护席位，`V47-RC-3`）；"
    "冷启动前沿增设 `graduation_eligible` 专席（`V47-RC-6`）；"
    "纯 `zvp_compute_skip` 经真实 `source_incumbent_episode_id` 归因防误锁 `auto_fast_track`（`V47-RC-12`）；"
    "隐藏期投影剔除 `warmup_wait_seconds` 并对齐 Mode B 裁判有效预算"
    "（守恒 `12/origin & 4000 total` IPC 硬上限，`V47-RC-8`）；"
    "0 工件时直达 `list_model_tools()` 与 `brief()`（`≤10,000` 字符）透传库无关短面板表格训练引导"
    "（`V47-RC-9`），对齐外循环 `0.90` 探针棘轮上限与接力 `scalar_only` 真实在任基线（`V47-RC-13`）。"
)
_V31_BANNER_SUMMARY = _RELEASE_BANNER_SUMMARY


@dataclass(frozen=True)
class ReleaseVariant:
    slug: str
    template_rel: str
    suite_id: str
    persist_suffix: str
    h1_template: str
    evo_label_template: str


RELEASE_VARIANTS: tuple[ReleaseVariant, ...] = (
    ReleaseVariant(
        slug="GH1_ModeA_CPU_C12",
        template_rel=MODE_A_TEMPLATE,
        suite_id="greenhouse.control.climate@1",
        persist_suffix="gh1_mode_a_cpu_c12",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · 温室控制单域 Mode A CPU 纯 Harness 版"
            "（greenhouse.control.climate@1 · 并发 12 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · CPU High-RAM）"
        ),
        evo_label_template=(
            "Colab CPU · {rel} ({sha}) 温室控制单域 Mode A 纯Harness自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 8训2留出 · 去官僚门控+无棘轮探针+SE校准内循环+"
            "24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
    ReleaseVariant(
        slug="GH1_ModeB_GPU_C8",
        template_rel=MODE_B_TEMPLATE,
        suite_id="greenhouse.control.climate@1",
        persist_suffix="gh1_mode_b_gpu_c8",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · 温室控制单域 Mode B GPU 自主建模版"
            "（greenhouse.control.climate@1 · 并发 8 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · NVIDIA GPU）"
        ),
        evo_label_template=(
            "Colab GPU · {rel} ({sha}) 温室控制单域 Mode B 自主建模自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 8训2留出 · Chronos预训练激活+保号融合+SE校准内循环+"
            "24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
    ReleaseVariant(
        slug="Lake1_ModeA_CPU_C12",
        template_rel=MODE_A_TEMPLATE,
        suite_id="aquatics.neon.daily@1",
        persist_suffix="lake1_mode_a_cpu_c12",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · NEON 湖泊生态 Mode A CPU 纯 Harness 版"
            "（aquatics.neon.daily@1 · 并发 12 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · CPU High-RAM）"
        ),
        evo_label_template=(
            "Colab CPU · {rel} ({sha}) NEON湖泊生态 Mode A 纯Harness自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 8训2留出 · 去官僚门控+无棘轮探针+完整气象+"
            "24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
    ReleaseVariant(
        slug="Lake1_ModeB_GPU_C8",
        template_rel=MODE_B_TEMPLATE,
        suite_id="aquatics.neon.daily@1",
        persist_suffix="lake1_mode_b_gpu_c8",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · NEON 湖泊生态 Mode B GPU 自主建模版"
            "（aquatics.neon.daily@1 · 并发 8 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · NVIDIA GPU）"
        ),
        evo_label_template=(
            "Colab GPU · {rel} ({sha}) NEON湖泊生态 Mode B 自主建模自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 8训2留出 · Chronos预训练激活+保号融合+完整气象+"
            "24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
    ReleaseVariant(
        slug="MC2_ModeA_CPU_C12",
        template_rel=MODE_A_TEMPLATE,
        suite_id="microcosm.control.world_model@2",
        persist_suffix="mc2_mode_a_cpu_c12",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · 微宇宙控制世界模型 @2 Mode A CPU 纯 Harness 版"
            "（microcosm.control.world_model@2 · 并发 12 · 4 训 2 留出物理孔隔离 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · CPU High-RAM）"
        ),
        evo_label_template=(
            "Colab CPU · {rel} ({sha}) 微宇宙控制世界模型@2 Mode A 纯Harness自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 4训2留出物理孔隔离 · 去官僚门控+无棘轮探针+"
            "SE校准内循环+24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
    ReleaseVariant(
        slug="MC2_ModeB_GPU_C8",
        template_rel=MODE_B_TEMPLATE,
        suite_id="microcosm.control.world_model@2",
        persist_suffix="mc2_mode_b_gpu_c8",
        h1_template=(
            "# EcologyRSI-DSH {rel} ({sha}) · 微宇宙控制世界模型 @2 Mode B GPU 自主建模版"
            "（microcosm.control.world_model@2 · 并发 8 · 4 训 2 留出物理孔隔离 · "
            "Sage-S2.1-Flash-Data · 24h目标预算+自动续跑留出验证（可配置） · NVIDIA GPU）"
        ),
        evo_label_template=(
            "Colab GPU · {rel} ({sha}) 微宇宙控制世界模型@2 Mode B 自主建模自进化 "
            "(并发{{ECOGYM_CONCURRENCY}} · 4训2留出物理孔隔离 · Chronos预训练激活+保号融合+"
            "SE校准内循环+24h目标预算+自动续跑留出验证（可配置）)"
        ),
    ),
)
V31_VARIANTS = RELEASE_VARIANTS


def _notebooks_dir_rel(release_tag: str) -> str:
    tag = release_tag.lower()
    return f"dist/{tag}_notebooks"


def _git_short_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "nogit00"


def list_release_source_files(repo_root: Path) -> list[str]:
    """Return sorted relative POSIX paths for tracked + untracked non-ignored ``src/`` + packaging files."""

    targets = [*TARBALL_TOP_DIRS, *TARBALL_TOP_FILES]
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *targets],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    rels: list[str] = []
    if proc.returncode == 0 and proc.stdout:
        for raw in proc.stdout.split(b"\x00"):
            if not raw:
                continue
            rel = raw.decode("utf-8")
            full = repo_root / rel
            if (
                full.is_file()
                and "__pycache__" not in full.parts
                and not any(part.endswith(".egg-info") for part in full.parts)
                and not rel.endswith((".pyc", ".pyo"))
                and full.name != ".DS_Store"
            ):
                rels.append(rel)
    else:
        for top_file in TARBALL_TOP_FILES:
            if (repo_root / top_file).is_file():
                rels.append(top_file)
        for top_dir in TARBALL_TOP_DIRS:
            base = repo_root / top_dir
            if base.is_dir():
                for path in sorted(base.rglob("*")):
                    if (
                        path.is_file()
                        and "__pycache__" not in path.parts
                        and not any(part.endswith(".egg-info") for part in path.parts)
                        and not path.name.endswith((".pyc", ".pyo"))
                        and path.name != ".DS_Store"
                    ):
                        rels.append(path.relative_to(repo_root).as_posix())
    return sorted(set(rels))


def build_deterministic_src_tarball_bytes(repo_root: Path) -> tuple[bytes, list[str]]:
    """Build deterministic gzip-compressed tar archive bytes with fixed mtime/uid/gid/order."""

    rels = list_release_source_files(repo_root)
    if not rels:
        raise RuntimeError(f"No source files found under {repo_root}")

    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz_fp,
        tarfile.open(fileobj=gz_fp, mode="w", format=tarfile.PAX_FORMAT) as tf,
    ):
        for rel in rels:
            full = repo_root / rel
            data = full.read_bytes()
            st = full.stat()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mode = 0o755 if (st.st_mode & 0o111) else 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue(), rels


def compute_deterministic_src_sha(repo_root: Path) -> str:
    data, _ = build_deterministic_src_tarball_bytes(repo_root)
    return hashlib.sha256(data).hexdigest()


def write_deterministic_src_tarball(repo_root: Path, out_path: Path | None = None) -> tuple[Path, str, int]:
    """Write ``dist/ecogym-src-v16-final.tar.gz`` atomically and return ``(path, sha256, n_files)``."""

    dst = out_path if out_path is not None else (repo_root / SRC_TARBALL_REL)
    dst.parent.mkdir(parents=True, exist_ok=True)
    data, rels = build_deterministic_src_tarball_bytes(repo_root)
    sha = hashlib.sha256(data).hexdigest()
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    return dst, sha, len(rels)


def _cell_source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _set_cell_source_text(cell: dict[str, Any], text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _update_template_notebook(
    nb: dict[str, Any],
    *,
    release_tag: str,
    git_sha: str,
    src_sha: str,
) -> dict[str, Any]:
    """Sync ``EXPECTED_SRC_SHA`` and Cell 0 release baseline banner idempotently."""

    updated = copy.deepcopy(nb)
    release_upper = release_tag.upper()
    sha12 = src_sha[:12]

    # 1. Update Cell 0 markdown heading + baseline bullet idempotently
    c0 = updated["cells"][0]
    c0_text = _cell_source_text(c0)
    c0_lines = c0_text.splitlines(keepends=True)
    if c0_lines and c0_lines[0].startswith("# EcologyRSI-DSH "):
        c0_lines[0] = re.sub(r"^(# EcologyRSI-DSH )V\d+", rf"\1{release_upper}", c0_lines[0])

    new_banner_line = (
        f"  - **最新交付基线（{release_upper} Commit `{git_sha}` · SHA256 `{sha12}`）**：{_RELEASE_BANNER_SUMMARY}\n"
    )
    out_lines: list[str] = []
    inserted = False
    for line in c0_lines:
        # Remove any previous banner line for the same release tag so repeated runs are idempotent.
        if f"最新交付基线（{release_upper} Commit `" in line or f"**{release_upper} 交付基线（Commit `" in line:
            if not inserted:
                out_lines.append(new_banner_line)
                inserted = True
            continue
        # Demote prior "最新交付基线（Vxx Commit ..." to "Vxx 交付基线（Commit ..."
        m_prev = re.match(r"^(\s*-\s+\*\*)最新交付基线（(V\d+)\s+(Commit\s+`[^`]+`[^）]*)）(\*\*：.*)$", line)
        if m_prev:
            if not inserted:
                out_lines.append(new_banner_line)
                inserted = True
            suffix = "\n" if line.endswith("\n") else ""
            demoted = f"{m_prev.group(1)}{m_prev.group(2)} 交付基线（{m_prev.group(3)}）{m_prev.group(4)}{suffix}"
            out_lines.append(demoted)
            continue
        out_lines.append(line)
    if not inserted:
        out_lines.append(new_banner_line)
    _set_cell_source_text(c0, "".join(out_lines))

    # 2. Update every EXPECTED_SRC_SHA, EXPECTED_GIT_COMMIT, EXPECTED_RELEASE_TAG & Cell 4 banner comments.
    sha_updates = 0
    for idx, cell in enumerate(updated["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = _cell_source_text(cell)
        new_text, n_sub = EXPECTED_SRC_SHA_RE.subn(rf"\g<1>{src_sha}\g<3>", text)
        if n_sub:
            sha_updates += n_sub
        new_text, _ = EXPECTED_GIT_COMMIT_RE.subn(rf"\g<1>{git_sha}\g<3>", new_text)
        new_text, _ = EXPECTED_RELEASE_TAG_RE.subn(rf"\g<1>{release_upper}\g<3>", new_text)
        if idx == 4:
            new_text = CELL4_BANNER_COMMENT_RE.sub(rf"\g<1>{release_upper}\g<2>", new_text)
        if new_text != text:
            _set_cell_source_text(cell, new_text)
    if sha_updates < 2:
        raise ValueError(f"Expected >= 2 EXPECTED_SRC_SHA assignments in template, updated {sha_updates}")
    return updated


def _specialize_variant_notebook(
    template_nb: dict[str, Any],
    variant: ReleaseVariant,
    *,
    release_tag: str,
    git_sha: str,
) -> dict[str, Any]:
    """Generate a single-suite V31 Colab notebook from a synced template."""

    nb = copy.deepcopy(template_nb)
    release_lower = release_tag.lower()
    release_upper = release_tag.upper()
    persist_name = f"{release_lower}_{git_sha}_{variant.persist_suffix}"

    # Cell 0 H1 heading
    c0_lines = _cell_source_text(nb["cells"][0]).splitlines(keepends=True)
    if not c0_lines:
        raise ValueError("Empty Cell 0 in notebook template")
    c0_lines[0] = variant.h1_template.format(rel=release_upper, sha=git_sha) + (
        "\n" if c0_lines[0].endswith("\n") else ""
    )
    _set_cell_source_text(nb["cells"][0], "".join(c0_lines))

    # Cells 1, 2, 3: DRIVE_PERSIST_DIR assignment
    persist_updates = 0
    for ci in (1, 2, 3):
        cell = nb["cells"][ci]
        text = _cell_source_text(cell)
        new_text, n_sub = DRIVE_PERSIST_ASSIGN_RE.subn(rf"\g<1>{persist_name}\g<3>", text)
        if n_sub:
            persist_updates += n_sub
            _set_cell_source_text(cell, new_text)
    if persist_updates < 3:
        raise ValueError(f"Expected DRIVE_PERSIST_DIR updates in cells 1..3 for {variant.slug}, got {persist_updates}")

    # Cell 4: TARGET_EVOS
    c4 = nb["cells"][4]
    c4_text = _cell_source_text(c4)
    evo_label = variant.evo_label_template.format(rel=release_upper, sha=git_sha)
    target_entry = f'    ("{variant.suite_id}", f"{evo_label}"),'
    new_c4, n_evos = TARGET_EVOS_RE.subn(rf"\g<1>{target_entry}\g<3>", c4_text, count=1)
    if n_evos != 1:
        raise ValueError(f"Failed to replace TARGET_EVOS in Cell 4 for {variant.slug}")
    _set_cell_source_text(c4, new_c4)
    return nb


def _write_notebook(path: Path, nb: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def validate_notebook_ast(nb_path: Path) -> list[str]:
    """Verify every code cell (and any embedded ``python -c`` string literal) parses cleanly with ``ast.parse``."""

    errors: list[str] = []
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{nb_path}: invalid JSON ({exc})"]
    for idx, cell in enumerate(nb.get("cells") or ()):
        if cell.get("cell_type") != "code":
            continue
        src = _cell_source_text(cell)
        try:
            tree = ast.parse(src, filename=f"{nb_path.name}:cell{idx}")
        except SyntaxError as exc:
            errors.append(f"{nb_path}:cell{idx}: SyntaxError at line {exc.lineno}: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 3:
                continue
            for pos in range(1, len(node.elts) - 1):
                flag_el = node.elts[pos]
                code_el = node.elts[pos + 1]
                if (
                    isinstance(flag_el, ast.Constant)
                    and flag_el.value == "-c"
                    and isinstance(code_el, ast.Constant)
                    and isinstance(code_el.value, str)
                ):
                    prev_seg = ast.get_source_segment(src, node.elts[pos - 1]) or ""
                    if "python" in prev_seg.lower() or "sys.executable" in prev_seg.lower():
                        try:
                            ast.parse(code_el.value, filename=f"{nb_path.name}:cell{idx}:python-c")
                        except SyntaxError as exc:
                            errors.append(
                                f"{nb_path}:cell{idx}: embedded python -c SyntaxError at line "
                                f"{exc.lineno}: {exc.msg}"
                            )
    return errors


def _assigns_name(stmt: ast.stmt, target_name: str) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == target_name for t in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == target_name
    return False


def _if_tests_var_method(stmt: ast.stmt, var_names: Sequence[str], method: str = "is_file") -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    return (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == method
        and isinstance(test.func.value, ast.Name)
        and test.func.value.id in var_names
    )


def validate_neon_weather_overlay(nb_path: Path) -> list[str]:
    """Verify the NEON weather patch overlay sits at top-level *after* the ``data_all5_tar``/``data_tar`` if/else."""

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    found_cells: list[int] = []
    errors: list[str] = []
    for idx, cell in enumerate(nb.get("cells") or ()):
        if cell.get("cell_type") != "code":
            continue
        src = _cell_source_text(cell)
        if "neon_weather_patch" not in src:
            continue
        found_cells.append(idx)
        try:
            tree = ast.parse(src, filename=f"{nb_path.name}:cell{idx}")
        except SyntaxError as exc:
            errors.append(f"{nb_path}:cell{idx}: cannot inspect NEON overlay due to SyntaxError: {exc}")
            continue

        data_if_idx: int | None = None
        data_if_node: ast.If | None = None
        overlay_assign_idx: int | None = None
        overlay_if_idx: int | None = None

        for stmt_idx, stmt in enumerate(tree.body):
            if _if_tests_var_method(stmt, ("data_all5_tar", "data_tar"), "is_file") and stmt.orelse:
                data_if_idx = stmt_idx
                data_if_node = stmt
            if _assigns_name(stmt, "neon_weather_patch"):
                overlay_assign_idx = stmt_idx
            if _if_tests_var_method(stmt, ("neon_weather_patch",), "is_file"):
                overlay_if_idx = stmt_idx

        if data_if_idx is None or data_if_node is None:
            errors.append(f"{nb_path}:cell{idx}: missing top-level `if data_all5_tar/data_tar.is_file(): ... else:`")
            continue
        if overlay_assign_idx is None or overlay_if_idx is None:
            errors.append(
                f"{nb_path}:cell{idx}: `neon_weather_patch` overlay must sit at top-level (not nested inside if/else)"
            )
            continue
        if not (data_if_idx < overlay_assign_idx < overlay_if_idx):
            errors.append(
                f"{nb_path}:cell{idx}: `neon_weather_patch` overlay (stmts {overlay_assign_idx},{overlay_if_idx}) "
                f"must appear strictly AFTER data if/else block (stmt {data_if_idx})"
            )
        elif (data_if_node.end_lineno or 0) >= tree.body[overlay_assign_idx].lineno:
            errors.append(
                f"{nb_path}:cell{idx}: `neon_weather_patch` line {tree.body[overlay_assign_idx].lineno} "
                f"overlaps data if/else ending at line {data_if_node.end_lineno}"
            )
    if not found_cells:
        errors.append(f"{nb_path}: missing `neon_weather_patch` overlay cell")
    return errors


HARDCODED_232_RE = re.compile(r"\b23\.2\b")


def _extract_cell4_static_configs(cell4_src: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Safely evaluate static ``_BASE_EVOLVE_CFG`` and ``DOMAIN_EVOLVE_CFGS`` dicts from Cell 4."""

    tree = ast.parse(cell4_src)
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in ("_BASE_EVOLVE_CFG", "DOMAIN_EVOLVE_CFGS") for name in targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = {}
    exec(compile(mod, "<cell4-configs>", "exec"), {"__builtins__": {}}, ns)
    return ns["_BASE_EVOLVE_CFG"], ns["DOMAIN_EVOLVE_CFGS"]


def _has_best_effort_chronos_install(cell2_src: str) -> bool:
    """Confirm Cell 2 installs ``chronos-forecasting`` inside ``MODEL_VENV`` in a non-fatal ``try:`` block."""

    try:
        tree = ast.parse(cell2_src)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for sub in ast.walk(node):
            if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "run"):
                continue
            has_check_false = any(
                kw.arg == "check" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                for kw in sub.keywords
            )
            if not has_check_false:
                continue
            seg = ast.get_source_segment(cell2_src, sub) or ""
            if "chronos-forecasting" in seg and "MODEL_VENV" in seg:
                return True
    return False


def validate_colab_contracts(nb_path: Path, *, is_mode_b: bool) -> list[str]:
    """Verify Colab execution contracts: 24h default + auto-rollover, durable verify guard & Mode B ABI/replay."""

    errors: list[str] = []
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{nb_path}: invalid JSON ({exc})"]

    cells = nb.get("cells") or []
    if len(cells) < 5:
        return [f"{nb_path}: expected >= 5 cells, found {len(cells)}"]

    for idx, cell in enumerate(cells):
        src = _cell_source_text(cell)
        if HARDCODED_232_RE.search(src):
            errors.append(
                f"{nb_path}:cell{idx}: hardcoded 23.2 deadline forbidden; use ECOGYM_COLAB_MAX_HOURS"
            )

    c1_src = _cell_source_text(cells[1])
    c2_src = _cell_source_text(cells[2])
    c3_src = _cell_source_text(cells[3])
    c4_src = _cell_source_text(cells[4])

    if "if ver < 16:" not in c1_src:
        errors.append(f"{nb_path}:cell1: _find_bundle_in_persist_dirs must allow v16+ without an upper version cap")
    if not re.search(
        r'os\.environ\.get\("ECOGYM_COLAB_MAX_HOURS",\s*"24\.0"\)',
        c3_src,
    ):
        errors.append(f"{nb_path}:cell3: ECOGYM_COLAB_MAX_HOURS must default to '24.0' via os.environ.get")
    if "ECOGYM_COLAB_MAX_HOURS" not in c4_src:
        errors.append(f"{nb_path}:cell4: missing ECOGYM_COLAB_MAX_HOURS")
    elif not re.search(
        r'ECOGYM_COLAB_MAX_HOURS\s*=\s*float\(os\.environ\.get\("ECOGYM_COLAB_MAX_HOURS",\s*"24\.0"\)\)',
        c4_src,
    ):
        errors.append(f"{nb_path}:cell4: ECOGYM_COLAB_MAX_HOURS must default to '24.0' via os.environ.get")
    if not re.search(r"time\.time\(\)\s*\+\s*ECOGYM_COLAB_MAX_HOURS\s*\*\s*3600\.0", c4_src):
        errors.append(
            f"{nb_path}:cell4: deadline_unix must be computed from evolution start time "
            "(time.time() + ECOGYM_COLAB_MAX_HOURS * 3600.0), not subtracting VM setup overhead"
        )
    if not re.search(
        r'POST_FINISH_HOLD_HOURS\s*=\s*max\(0\.0,\s*float\(os\.environ\.get\("ECOGYM_POST_FINISH_HOLD_HOURS",\s*"0\.25"\)\s*or\s*"0\.25"\)\)',
        c4_src,
    ):
        errors.append(
            f"{nb_path}:cell4: POST_FINISH_HOLD_HOURS must default to 0.25h via ECOGYM_POST_FINISH_HOLD_HOURS"
        )
    if re.search(r"POST_FINISH_HOLD_HOURS\s*=\s*6\.0\b", c4_src):
        errors.append(f"{nb_path}:cell4: legacy hardcoded POST_FINISH_HOLD_HOURS = 6.0 is forbidden")
    if "EXPECTED_RELEASE_TAG" not in c3_src or "EXPECTED_RELEASE_TAG" not in c4_src:
        errors.append(f"{nb_path}:cell3/4: missing dynamic EXPECTED_RELEASE_TAG release banner sync")
    if STALE_CELL4_RELEASE_RE.search(c4_src):
        errors.append(f"{nb_path}:cell4: hardcoded 'Colab [Pro+] Vxx' banner forbidden; use EXPECTED_RELEASE_TAG")
    if "ECOGYM_FORCE_CONCURRENCY" not in c3_src or "ECOGYM_FORCE_CONCURRENCY" not in c4_src:
        errors.append(f"{nb_path}:cell3/4: missing ECOGYM_FORCE_CONCURRENCY hardware-aware concurrency override")
    if "ECOGYM_AUTO_ROLLOVER" not in c4_src or "ECOGYM_MAX_ROLLOVERS" not in c4_src:
        errors.append(f"{nb_path}:cell4: missing ECOGYM_AUTO_ROLLOVER / ECOGYM_MAX_ROLLOVERS rollover controls")
    if "ECOGYM_CHAIN_HARNESS" not in c4_src or "rollover_child_run_id" not in c4_src:
        errors.append(f"{nb_path}:cell4: missing ECOGYM_CHAIN_HARNESS / rollover_child_run_id chain tracking")
    if "--no-auto-resume" not in c3_src:
        errors.append(
            f"{nb_path}:cell3: ecogym serve must pass --no-auto-resume so Cell 4 owns deadline-refreshed resume"
        )
    if '"concurrency": ECOGYM_CONCURRENCY' not in c4_src:
        errors.append(f"{nb_path}:cell4: resume_body must include '\"concurrency\": ECOGYM_CONCURRENCY'")
    if not re.search(r'latest_status\s+in\s+\([^)]*"failed"[^)]*\)', c4_src):
        errors.append(f"{nb_path}:cell4: auto-resume status check must include 'failed'")
    if "AUTO_VERIFY_HOLDOUT" not in c4_src or '"force": True' not in c4_src:
        errors.append(
            f"{nb_path}:cell4: interrupted holdout recovery must send AUTO_VERIFY_HOLDOUT with '\"force\": True'"
        )
    if "LeakageError" not in c4_src or "failures" not in c4_src:
        errors.append(
            f"{nb_path}:cell4: holdout recovery guard must inspect durable verified.failures / LeakageError"
        )
    if "HOLDOUT_RECOVERY_MAX_RETRIES" not in c4_src or "KEEPALIVE_AUTO_VERIFY_HOLDOUT" not in c4_src:
        errors.append(
            f"{nb_path}:cell4: keepalive loop must check _needs_holdout_recovery with bounded retries/backoff"
        )
    # V45 WS-3 lifecycle contracts: VM-aware 23h cap, keepalive service_down auto-resume, tunnel HTTP probe,
    # startup HTTP error reporting + guaranteed INIT_SYNC, rollover deferral handling, and hardware-clamped labels.
    for vm_var in ("ECOGYM_VM_BORN_TS", "ECOGYM_VM_HARD_CAP_HOURS", "ECOGYM_MIN_ROLLOVER_VM_HOURS"):
        if vm_var not in c1_src or vm_var not in c3_src or vm_var not in c4_src:
            errors.append(f"{nb_path}:cell1/3/4: missing VM lifecycle env contract {vm_var}")
    if "_clamp_vm_deadline" not in c4_src or '"vm_born_ts"' not in c4_src or '"vm_hard_cap_hours"' not in c4_src:
        errors.append(
            f"{nb_path}:cell4: missing VM-aware deadline clamping (_clamp_vm_deadline / vm_born_ts / vm_hard_cap_hours)"
        )
    if (
        "_needs_service_down_resume" not in c4_src
        or "ECOGYM_SERVICE_DOWN_WAIT_HOURS" not in c4_src
        or "/api/models/check" not in c4_src
        or '"quota_probe"' not in c4_src
        or '"refresh": True' not in c4_src
        or "deadline_relay_checkpoint" not in c4_src
        or "KEEPALIVE_AUTO_RESUME" not in c4_src
    ):
        errors.append(
            f"{nb_path}:cell4: missing LC-2 bounded keepalive auto-resume / quota_probe / relay-checkpoint parity"
        )
    if "ROLLOVER_DEFERRED" not in c4_src or "insufficient_vm_lifetime" not in c4_src:
        errors.append(f"{nb_path}:cell4: missing LC-3 rollover deferral handling (ROLLOVER_DEFERRED)")
    if "_probe_tunnel_http_liveness" not in c3_src:
        errors.append(f"{nb_path}:cell3: missing LC-6d live HTTP liveness probe in _ensure_web_and_tunnel")
    if "_format_http_error" not in c4_src or "STARTUP_ERROR" not in c4_src:
        errors.append(f"{nb_path}:cell4: missing LC-6d structured startup HTTP error handling + INIT_SYNC")
    if "_eff_c1" not in c1_src or "mode_b_gpu_c8 " in c1_src:
        errors.append(f"{nb_path}:cell1: .mount_check must record hardware-clamped effective concurrency (_eff_c1)")
    if "_format_effective_evo_label" not in c4_src or "{ECOGYM_CONCURRENCY}" not in c4_src:
        errors.append(f"{nb_path}:cell4: TARGET_EVOS label must reflect hardware-clamped ECOGYM_CONCURRENCY")
    for meta_key in ('"src_sha256"', '"git_commit"', '"gpu_name"', '"vram_gb"', '"cuda_sm"'):
        if meta_key not in c3_src:
            errors.append(f"{nb_path}:cell3: meta.json must record {meta_key} provenance")
    if "ledger_verifications_summary.json" not in c3_src:
        errors.append(
            f"{nb_path}:cell3: verifications.tar.gz sync must export ledger_verifications_summary.json "
            "when ledger verification events exist"
        )

    try:
        base_cfg, domain_cfgs = _extract_cell4_static_configs(c4_src)
    except Exception as exc:
        errors.append(f"{nb_path}:cell4: failed to extract static _BASE_EVOLVE_CFG/DOMAIN_EVOLVE_CFGS ({exc})")
        return errors

    if base_cfg.get("auto_rollover") is not True:
        errors.append(f"{nb_path}:cell4: _BASE_EVOLVE_CFG must set auto_rollover=True")
    if float(base_cfg.get("rollover_session_hours") or 0.0) != 24.0:
        errors.append(
            f"{nb_path}:cell4: _BASE_EVOLVE_CFG must set rollover_session_hours=24.0, "
            f"got {base_cfg.get('rollover_session_hours')!r}"
        )
    if int(base_cfg.get("max_rollovers") or 0) != 8:
        errors.append(
            f"{nb_path}:cell4: _BASE_EVOLVE_CFG must set max_rollovers=8, got {base_cfg.get('max_rollovers')!r}"
        )

    base_boot = base_cfg.get("bootstrap_max_steps")
    if (
        not isinstance(base_boot, int)
        or isinstance(base_boot, bool)
        or base_boot < MIN_COLAB_BOOTSTRAP_MAX_STEPS
    ):
        errors.append(
            f"{nb_path}:cell4: expected bootstrap_max_steps >= {MIN_COLAB_BOOTSTRAP_MAX_STEPS} "
            f"(default {DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS}), got {base_boot!r}"
        )

    expected_conc = 8 if is_mode_b else 12
    expected_ev_min = 75.0 if is_mode_b else 60.0

    if is_mode_b:
        if not _has_best_effort_chronos_install(c2_src):
            errors.append(
                f"{nb_path}:cell2: Mode B must include best-effort non-fatal (try + check=False) "
                "chronos-forecasting install in MODEL_VENV"
            )
        if "-c" not in c2_src or "onnxruntime" not in c2_src:
            errors.append(
                f"{nb_path}:cell2: Mode B optional installs must pin CUDA torch/onnxruntime ABI via constraints (-c)"
            )
        if "version_satisfies_spec" not in c3_src:
            errors.append(
                f"{nb_path}:cell3: Mode B replay_code must verify installed versions via version_satisfies_spec"
            )
        if "snapshot_download" in c2_src or "snapshot_download" in c3_src or "snapshot_download" in c4_src:
            errors.append(f"{nb_path}: Mode B must not pre-download weights via snapshot_download")
        if "HF_HUB_OFFLINE" not in c3_src or "TRANSFORMERS_OFFLINE" not in c3_src:
            errors.append(f"{nb_path}:cell3: Mode B must preserve HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 checks")
        if "'HF_TOKEN' not in os.environ" not in c3_src or '"HF_TOKEN" not in trainer_env' not in c3_src:
            errors.append(f"{nb_path}:cell3: Mode B must preserve host-only HF_TOKEN isolation checks")
        if base_cfg.get("model_pretrained_enabled") is not True:
            errors.append(
                f"{nb_path}:cell4: Mode B must set model_pretrained_enabled=True, "
                f"got {base_cfg.get('model_pretrained_enabled')!r}"
            )
        if (
            "ECOGYM_COLAB_L4_SAFE_CAP_HOURS" not in c4_src
            or "ECOGYM_COLAB_GPU_SAFE_CAP_HOURS" not in c4_src
            or "ECOGYM_COLAB_MAX_HOURS > 11.0" not in c4_src
        ):
            errors.append(
                f"{nb_path}:cell4: Mode B must expose opt-in ECOGYM_COLAB_GPU_SAFE_CAP_HOURS "
                "(and legacy ECOGYM_COLAB_L4_SAFE_CAP_HOURS) for both L4 and T4 GPUs, "
                "and print a clear Drive-sync + rollover note when ECOGYM_COLAB_MAX_HOURS > 11.0"
            )
        if "ECOGYM_COLAB_MAX_HOURS = 11.0" in c4_src:
            errors.append(
                f"{nb_path}:cell4: Mode B must NOT silently hard-clamp ECOGYM_COLAB_MAX_HOURS = 11.0"
            )
        if "_recommend_mode_b_concurrency" not in c4_src or "legacy_fp16" not in c3_src or "legacy_fp16" not in c4_src:
            errors.append(
                f"{nb_path}:cell3/4: Mode B must mirror hardware-aware CPU/RAM/GPU concurrency sizing "
                "(legacy_fp16 <= 4)"
            )
        if "/api/models/tools/release-idle" not in c4_src:
            errors.append(
                f"{nb_path}:cell4: Mode B must release idle GPU worker models via "
                "/api/models/tools/release-idle on finish"
            )
    else:
        if base_cfg.get("model_pretrained_enabled") is not False:
            errors.append(
                f"{nb_path}:cell4: Mode A must keep model_pretrained_enabled=False, "
                f"got {base_cfg.get('model_pretrained_enabled')!r}"
            )
        if "ECOGYM_CONCURRENCY" not in c3_src or "ECOGYM_CONCURRENCY" not in c4_src:
            errors.append(f"{nb_path}: Mode A must support ECOGYM_CONCURRENCY env override in Cells 3 and 4")
        if "ECOGYM_MAX_CONCURRENT_EPISODES" not in c3_src:
            errors.append(f"{nb_path}:cell3: Mode A missing ECOGYM_MAX_CONCURRENT_EPISODES")
        if "ECOGYM_UPSTREAM_MAX_INFLIGHT" not in c3_src or '"20"' not in c3_src:
            errors.append(f"{nb_path}:cell3: Mode A must default ECOGYM_UPSTREAM_MAX_INFLIGHT to '20'")

    for sid, cfg in domain_cfgs.items():
        if cfg.get("concurrency") != expected_conc:
            errors.append(
                f"{nb_path}:cell4: {sid} expected concurrency={expected_conc}, got {cfg.get('concurrency')!r}"
            )
        if cfg.get("minutes") != 35.0:
            errors.append(f"{nb_path}:cell4: {sid} expected minutes=35.0, got {cfg.get('minutes')!r}")
        if int(cfg.get("relay_stages", 1)) >= 2 and cfg.get("evolver_minutes") != expected_ev_min:
            errors.append(
                f"{nb_path}:cell4: {sid} expected evolver_minutes={expected_ev_min}, got {cfg.get('evolver_minutes')!r}"
            )
        cfg_boot = cfg.get("bootstrap_max_steps")
        if (
            not isinstance(cfg_boot, int)
            or isinstance(cfg_boot, bool)
            or cfg_boot < MIN_COLAB_BOOTSTRAP_MAX_STEPS
        ):
            errors.append(
                f"{nb_path}:cell4: {sid} expected bootstrap_max_steps >= {MIN_COLAB_BOOTSTRAP_MAX_STEPS} "
                f"(default {DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS}), got {cfg_boot!r}"
            )
        if cfg.get("model_pretrained_enabled") is not is_mode_b:
            errors.append(
                f"{nb_path}:cell4: {sid} expected model_pretrained_enabled={is_mode_b}, "
                f"got {cfg.get('model_pretrained_enabled')!r}"
            )
    return errors


validate_v31_colab_contracts = validate_colab_contracts


def _extract_expected_shas(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    shas: list[str] = []
    for cell in nb.get("cells") or ():
        if cell.get("cell_type") != "code":
            continue
        src = _cell_source_text(cell)
        for m in EXPECTED_SRC_SHA_RE.finditer(src):
            shas.append(m.group(2))
    return shas


def _extract_expected_release_tags(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    tags: list[str] = []
    for cell in nb.get("cells") or ():
        if cell.get("cell_type") != "code":
            continue
        src = _cell_source_text(cell)
        for m in EXPECTED_RELEASE_TAG_RE.finditer(src):
            tags.append(m.group(2))
    return tags


def _docstring_constant_nodes(tree: ast.AST) -> set[ast.AST]:
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            docs.add(node.body[0].value)
    return docs


def check_source_purity(source_text: str, rel_path: str, *, check_ext_libs: bool = True) -> list[str]:
    """AST-scoped core purity check on executable code & non-docstring string constants."""

    violations: list[str] = []
    tree = ast.parse(source_text, filename=rel_path)
    doc_nodes = _docstring_constant_nodes(tree)
    dom_pat = re.compile("|".join(re.escape(w) for w in FORBIDDEN_DOMAIN_TERMS), re.IGNORECASE)
    lib_pat = (
        re.compile("|".join(re.escape(w) for w in FORBIDDEN_EXT_LIB_TERMS), re.IGNORECASE)
        if check_ext_libs
        else None
    )

    for node in ast.walk(tree):
        val: str | None = None
        kind = ""
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node in doc_nodes:
                continue
            val = node.value
            kind = "str"
        elif isinstance(node, ast.Name):
            val = node.id
            kind = "name"
        elif isinstance(node, ast.Attribute):
            val = node.attr
            kind = "attr"
        elif isinstance(node, ast.alias):
            val = node.name
            kind = "import"
        elif isinstance(node, ast.ImportFrom) and node.module:
            val = node.module
            kind = "from_import"
        if not val:
            continue
        m_dom = dom_pat.search(val)
        if m_dom:
            violations.append(f"{rel_path}:{lineno}: domain/site leak ({kind}) matched '{m_dom.group(0)}'")
        if lib_pat is not None:
            m_lib = lib_pat.search(val)
            if m_lib:
                violations.append(f"{rel_path}:{lineno}: external-library leak ({kind}) matched '{m_lib.group(0)}'")
    return violations


def validate_core_purity(repo_root: Path) -> list[str]:
    """Verify zero hardcoded domain/site/external-library leakage in core modules."""

    violations: list[str] = []
    for rel_dir in CORE_PURITY_DOMAIN_DIRS:
        base = repo_root / rel_dir
        if not base.is_dir():
            violations.append(f"Missing core directory: {rel_dir}")
            continue
        for py_path in sorted(base.rglob("*.py")):
            rel = py_path.relative_to(repo_root).as_posix()
            check_libs = rel not in EXT_LIB_ALLOWLIST_REL
            try:
                src = py_path.read_text(encoding="utf-8")
            except OSError as exc:
                violations.append(f"{rel}: unable to read ({exc})")
                continue
            violations.extend(check_source_purity(src, rel, check_ext_libs=check_libs))
    for rel_file in CORE_PURITY_EXTRA_FILES:
        py_path = repo_root / rel_file
        if not py_path.is_file():
            continue
        try:
            src = py_path.read_text(encoding="utf-8")
        except OSError as exc:
            violations.append(f"{rel_file}: unable to read ({exc})")
            continue
        violations.extend(check_source_purity(src, rel_file, check_ext_libs=True))
    return violations


def build_release(
    repo_root: Path,
    *,
    release_tag: str = DEFAULT_RELEASE,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Build deterministic tarball, sync ``colab/`` templates, and generate ``dist/v31_notebooks/``."""

    eff_sha = git_sha or _git_short_head(repo_root)
    tar_path, src_sha, n_files = write_deterministic_src_tarball(repo_root)

    synced_templates: dict[str, dict[str, Any]] = {}
    for tpl_rel in (MODE_A_TEMPLATE, MODE_B_TEMPLATE):
        tpl_path = repo_root / tpl_rel
        nb_orig = json.loads(tpl_path.read_text(encoding="utf-8"))
        nb_synced = _update_template_notebook(
            nb_orig, release_tag=release_tag, git_sha=eff_sha, src_sha=src_sha
        )
        _write_notebook(tpl_path, nb_synced)
        synced_templates[tpl_rel] = nb_synced

    nb_dir_rel = _notebooks_dir_rel(release_tag)
    nb_dir = repo_root / nb_dir_rel
    nb_dir.mkdir(parents=True, exist_ok=True)
    rel_upper = release_tag.upper()
    for stale in nb_dir.glob(f"EcologyRSI_Colab_{rel_upper}_*.ipynb"):
        stale.unlink()

    generated: list[str] = []
    for variant in V31_VARIANTS:
        out_name = f"EcologyRSI_Colab_{rel_upper}_{eff_sha}_{variant.slug}.ipynb"
        out_path = nb_dir / out_name
        nb_var = _specialize_variant_notebook(
            synced_templates[variant.template_rel],
            variant,
            release_tag=release_tag,
            git_sha=eff_sha,
        )
        _write_notebook(out_path, nb_var)
        generated.append(out_path.relative_to(repo_root).as_posix())

    return {
        "release": release_tag,
        "git_sha": eff_sha,
        "src_sha256": src_sha,
        "tarball": tar_path.relative_to(repo_root).as_posix(),
        "tarball_files": n_files,
        "templates": [MODE_A_TEMPLATE, MODE_B_TEMPLATE],
        "notebooks": generated,
    }


def check_release(
    repo_root: Path,
    *,
    release_tag: str = DEFAULT_RELEASE,
    require_dist: bool = True,
) -> list[str]:
    """Run all read-only V31 validators: AST, NEON overlay, V31 Colab contracts, SHA parity, and core purity."""

    errors: list[str] = []
    expected_sha = compute_deterministic_src_sha(repo_root)
    rel_upper = release_tag.upper()

    # 1. Core purity
    errors.extend(validate_core_purity(repo_root))

    # 2. Colab templates: AST, NEON overlay, V31 contracts, SHA parity, Cell 0 banner
    for tpl_rel, is_mode_b in ((MODE_A_TEMPLATE, False), (MODE_B_TEMPLATE, True)):
        tpl_path = repo_root / tpl_rel
        if not tpl_path.is_file():
            errors.append(f"Missing template notebook: {tpl_rel}")
            continue
        errors.extend(validate_notebook_ast(tpl_path))
        errors.extend(validate_neon_weather_overlay(tpl_path))
        errors.extend(validate_v31_colab_contracts(tpl_path, is_mode_b=is_mode_b))
        shas = _extract_expected_shas(tpl_path)
        if len(shas) < 2:
            errors.append(f"{tpl_rel}: expected >= 2 EXPECTED_SRC_SHA assignments, found {len(shas)}")
        for s in shas:
            if s != expected_sha:
                errors.append(f"{tpl_rel}: EXPECTED_SRC_SHA mismatch ({s[:12]} != {expected_sha[:12]})")
        rtags = _extract_expected_release_tags(tpl_path)
        if len(rtags) < 2 or any(t != rel_upper for t in rtags):
            errors.append(f"{tpl_rel}: EXPECTED_RELEASE_TAG mismatch ({rtags} != {rel_upper})")
        c0 = _cell_source_text(json.loads(tpl_path.read_text(encoding="utf-8"))["cells"][0])
        if rel_upper not in c0 or expected_sha[:12] not in c0:
            errors.append(f"{tpl_rel}: Cell 0 missing {rel_upper} banner or SHA {expected_sha[:12]}")

    # 3. Tarball & generated V31 notebooks under dist/
    tar_path = repo_root / SRC_TARBALL_REL
    nb_dir_rel = _notebooks_dir_rel(release_tag)
    nb_dir = repo_root / nb_dir_rel
    check_dist = require_dist or tar_path.is_file() or nb_dir.is_dir()
    if check_dist:
        if not tar_path.is_file():
            errors.append(f"Missing tarball: {SRC_TARBALL_REL}")
        else:
            actual_tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            if actual_tar_sha != expected_sha:
                errors.append(
                    f"{SRC_TARBALL_REL}: SHA256 mismatch ({actual_tar_sha[:12]} != deterministic {expected_sha[:12]})"
                )

        if not nb_dir.is_dir():
            errors.append(f"Missing generated notebooks directory: {nb_dir_rel}")
        else:
            seen_persist_dirs: set[str] = set()
            for variant in V31_VARIANTS:
                matches = sorted(nb_dir.glob(f"EcologyRSI_Colab_{rel_upper}_*_{variant.slug}.ipynb"))
                if len(matches) != 1:
                    errors.append(
                        f"{nb_dir_rel}: expected exactly 1 notebook for {variant.slug}, found {len(matches)}"
                    )
                    continue
                nb_path = matches[0]
                is_mode_b = variant.template_rel == MODE_B_TEMPLATE
                errors.extend(validate_notebook_ast(nb_path))
                errors.extend(validate_neon_weather_overlay(nb_path))
                errors.extend(validate_v31_colab_contracts(nb_path, is_mode_b=is_mode_b))
                shas = _extract_expected_shas(nb_path)
                if len(shas) < 2 or any(s != expected_sha for s in shas):
                    errors.append(f"{nb_path.name}: EXPECTED_SRC_SHA mismatch vs {expected_sha[:12]}")
                rtags = _extract_expected_release_tags(nb_path)
                if len(rtags) < 2 or any(t != rel_upper for t in rtags):
                    errors.append(f"{nb_path.name}: EXPECTED_RELEASE_TAG mismatch ({rtags} != {rel_upper})")
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c0 = _cell_source_text(nb["cells"][0])
                if rel_upper not in c0 or expected_sha[:12] not in c0:
                    errors.append(f"{nb_path.name}: Cell 0 missing {rel_upper} or SHA {expected_sha[:12]}")
                c4 = _cell_source_text(nb["cells"][4])
                if f'"{variant.suite_id}"' not in c4:
                    errors.append(f"{nb_path.name}: Cell 4 missing suite {variant.suite_id}")
                for ci in (1, 2, 3):
                    m_p = DRIVE_PERSIST_ASSIGN_RE.search(_cell_source_text(nb["cells"][ci]))
                    if not m_p or variant.persist_suffix not in m_p.group(2):
                        errors.append(f"{nb_path.name}:cell{ci}: DRIVE_PERSIST_DIR missing {variant.persist_suffix}")
                    elif ci == 1:
                        seen_persist_dirs.add(m_p.group(2))
            if len(seen_persist_dirs) != len(V31_VARIANTS):
                errors.append(f"{nb_dir_rel}: DRIVE_PERSIST_DIR must be unique per variant")

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify deterministic V31 Colab release artifacts.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--release",
        nargs="?",
        const=DEFAULT_RELEASE,
        metavar="TAG",
        help=f"Generate/sync release artifacts (default: {DEFAULT_RELEASE})",
    )
    mode.add_argument("--check", action="store_true", help="Read-only verification of AST, overlay, SHA, and purity")
    parser.add_argument(
        "--tag",
        default=DEFAULT_RELEASE,
        help=f"Release tag for --check (default: {DEFAULT_RELEASE})",
    )
    parser.add_argument("--git-sha", default=None, help="Optional override for short git SHA")
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root path")
    parser.add_argument(
        "--allow-missing-dist",
        action="store_true",
        help="With --check, skip dist/ checks if dist/ has not been generated yet",
    )
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve()
    if args.release:
        info = build_release(root, release_tag=args.release, git_sha=args.git_sha)
        errors = check_release(root, release_tag=args.release, require_dist=True)
        if errors:
            print("RELEASE_CHECK_FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(json.dumps({"status": "ok", **info}, indent=2, ensure_ascii=False))
        return 0

    errors = check_release(root, release_tag=args.tag, require_dist=not args.allow_missing_dist)
    if errors:
        print("RELEASE_CHECK_FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "release": args.tag,
                "src_sha256": compute_deterministic_src_sha(root),
                "dist_checked": (root / SRC_TARBALL_REL).is_file(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
