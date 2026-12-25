#!/usr/bin/env python3
"""Automated deterministic source release, Colab notebook sync, and core-purity verifier (V30 Pillar 6).

Usage:
  python scripts/build_colab_release.py --release v30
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

MODE_A_TEMPLATE = "colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_TEMPLATE = "colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
SRC_TARBALL_REL = "dist/ecogym-src-v16-final.tar.gz"
V30_NOTEBOOKS_DIR_REL = "dist/v30_notebooks"

# Minimal reproducible build inputs needed for `uv pip install -e /opt/ecogym/repo` in Colab.
TARBALL_TOP_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    "MANIFEST.in",
    "LICENSE",
    "NOTICE",
)
TARBALL_TOP_DIRS: tuple[str, ...] = ("src",)

EXPECTED_SRC_SHA_RE = re.compile(r'^(EXPECTED_SRC_SHA\s*=\s*")([0-9a-fA-F]*)(")$', re.MULTILINE)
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

_V30_BANNER_SUMMARY = (
    "基于 4 路 V28 进化全量账本反证审计完成 6 大第一性原理架构重构——"
    "建立 `episodes/outcome.py` 唯一外生基础设施有效性真源与零死区重试↔复用闭环"
    "（彻底清除隐藏分数剪枝与离群锚定）、"
    "消除接力单锚自抵消并落地阶段局域探针门控与去零截断符号诚实 `auto_fast_track` VOI；"
    "`gateway.py` 落地运行全生命周期高水位流式吞吐追踪与独立节流补偿通道 + TCP 慢启动 AIMD 恢复；"
    "`tools.py`/`gates.py`/`evolver.py` 统一非短路两阶段门控、稀疏安全块 SE、"
    "非阻塞 `blend_opportunity` 与唯一本地塌陷/探针常量真源；"
    "Mode B 实现稀疏多目标掩码 GPU 训练、默认安全制品发现、诚实全目标策略校验、"
    "512 行分块 `sandbox_py` 前缀 OOF 与精确技能对齐 `ecotk.models`；"
    "协议层升级逐 `(target, horizon)` 稀疏可用性、逐目标分段护栏与稀疏 `calibration_pre` 左移，"
    "并配套确定性自动化发布同步流水线。"
)


@dataclass(frozen=True)
class ReleaseVariant:
    slug: str
    template_rel: str
    suite_id: str
    persist_suffix: str
    h1_template: str
    evo_label_template: str


V30_VARIANTS: tuple[ReleaseVariant, ...] = (
    ReleaseVariant(
        slug="GH1_ModeA_CPU_C8",
        template_rel=MODE_A_TEMPLATE,
        suite_id="greenhouse.control.climate@1",
        persist_suffix="gh1_mode_a_cpu_c8",
        h1_template=(
            "# EcologyRSI-DSH V30 ({sha}) · 温室控制单域 Mode A CPU 纯 Harness 版"
            "（greenhouse.control.climate@1 · 并发 8 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 23.2h自动留出验证 · CPU High-RAM）"
        ),
        evo_label_template=(
            "Colab CPU · V30 ({sha}) 温室控制单域 Mode A 纯Harness自进化 "
            "(并发8 · 8训2留出 · 严格外生有效性+流式节流预算+非短路门控+23.2h留出验证)"
        ),
    ),
    ReleaseVariant(
        slug="GH1_ModeB_GPU_C8",
        template_rel=MODE_B_TEMPLATE,
        suite_id="greenhouse.control.climate@1",
        persist_suffix="gh1_mode_b_gpu_c8",
        h1_template=(
            "# EcologyRSI-DSH V30 ({sha}) · 温室控制单域 Mode B GPU 自主建模版"
            "（greenhouse.control.climate@1 · 并发 8 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 23.2h自动留出验证 · NVIDIA L4 GPU）"
        ),
        evo_label_template=(
            "Colab GPU · V30 ({sha}) 温室控制单域 Mode B 自主建模自进化 "
            "(并发8 · 8训2留出 · 稀疏多目标掩码+分块OOF+技能对齐融合+23.2h留出验证)"
        ),
    ),
    ReleaseVariant(
        slug="Lake1_ModeA_CPU_C8",
        template_rel=MODE_A_TEMPLATE,
        suite_id="aquatics.neon.daily@1",
        persist_suffix="lake1_mode_a_cpu_c8",
        h1_template=(
            "# EcologyRSI-DSH V30 ({sha}) · NEON 湖泊生态 Mode A CPU 纯 Harness 版"
            "（aquatics.neon.daily@1 · 并发 8 · 8 训 2 留出 · Sage-S2.1-Flash-Data · 23.2h自动留出验证 · CPU High-RAM）"
        ),
        evo_label_template=(
            "Colab CPU · V30 ({sha}) NEON湖泊生态 Mode A 纯Harness自进化 "
            "(并发8 · 8训2留出 · 逐格稀疏协议+流式节流预算+完整气象+23.2h留出验证)"
        ),
    ),
    ReleaseVariant(
        slug="Lake1_ModeB_GPU_C8",
        template_rel=MODE_B_TEMPLATE,
        suite_id="aquatics.neon.daily@1",
        persist_suffix="lake1_mode_b_gpu_c8",
        h1_template=(
            "# EcologyRSI-DSH V30 ({sha}) · NEON 湖泊生态 Mode B GPU 自主建模版"
            "（aquatics.neon.daily@1 · 并发 8 · 8 训 2 留出 · "
            "Sage-S2.1-Flash-Data · 23.2h自动留出验证 · NVIDIA L4 GPU）"
        ),
        evo_label_template=(
            "Colab GPU · V30 ({sha}) NEON湖泊生态 Mode B 自主建模自进化 "
            "(并发8 · 8训2留出 · 逐格稀疏协议+稀疏多目标GPU训练+完整气象+23.2h留出验证)"
        ),
    ),
)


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
    """Return sorted relative POSIX paths for tracked ``src/`` + packaging metadata files."""

    targets = [*TARBALL_TOP_DIRS, *TARBALL_TOP_FILES]
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--", *targets],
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
            if full.is_file() and "__pycache__" not in full.parts and not rel.endswith((".pyc", ".pyo")):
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
        f"  - **最新交付基线（{release_upper} Commit `{git_sha}` · SHA256 `{sha12}`）**：{_V30_BANNER_SUMMARY}\n"
    )
    out_lines: list[str] = []
    inserted = False
    for line in c0_lines:
        # Remove any previous V30 banner line so repeated runs are idempotent
        if f"最新交付基线（{release_upper} Commit `" in line or f"**{release_upper} 交付基线（Commit `" in line:
            if not inserted:
                out_lines.append(new_banner_line)
                inserted = True
            continue
        # Demote prior "最新交付基线（V28 Commit ..." to "V28 交付基线（Commit ..."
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

    # 2. Update every EXPECTED_SRC_SHA assignment across code cells
    sha_updates = 0
    for cell in updated["cells"]:
        if cell.get("cell_type") != "code":
            continue
        text = _cell_source_text(cell)
        new_text, n_sub = EXPECTED_SRC_SHA_RE.subn(rf"\g<1>{src_sha}\g<3>", text)
        if n_sub:
            sha_updates += n_sub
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
    """Generate a single-suite C8 Colab notebook from a synced template."""

    nb = copy.deepcopy(template_nb)
    release_lower = release_tag.lower()
    persist_name = f"{release_lower}_{git_sha}_{variant.persist_suffix}"

    # Cell 0 H1 heading
    c0_lines = _cell_source_text(nb["cells"][0]).splitlines(keepends=True)
    if not c0_lines:
        raise ValueError("Empty Cell 0 in notebook template")
    c0_lines[0] = variant.h1_template.format(sha=git_sha) + ("\n" if c0_lines[0].endswith("\n") else "")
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
    evo_label = variant.evo_label_template.format(sha=git_sha)
    target_entry = f'    ("{variant.suite_id}", "{evo_label}"),'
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
    """Verify every code cell in ``nb_path`` parses cleanly with ``ast.parse``."""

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
            ast.parse(src, filename=f"{nb_path.name}:cell{idx}")
        except SyntaxError as exc:
            errors.append(f"{nb_path}:cell{idx}: SyntaxError at line {exc.lineno}: {exc.msg}")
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
    return violations


def build_release(
    repo_root: Path,
    *,
    release_tag: str = "v30",
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Build deterministic tarball, sync ``colab/`` templates, and generate ``dist/v30_notebooks/``."""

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

    nb_dir = repo_root / V30_NOTEBOOKS_DIR_REL
    nb_dir.mkdir(parents=True, exist_ok=True)
    rel_upper = release_tag.upper()
    for stale in nb_dir.glob(f"EcologyRSI_Colab_{rel_upper}_*.ipynb"):
        stale.unlink()

    generated: list[str] = []
    for variant in V30_VARIANTS:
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
    release_tag: str = "v30",
    require_dist: bool = True,
) -> list[str]:
    """Run all read-only Pillar 6 validators: AST, NEON overlay structure, SHA parity, and core purity."""

    errors: list[str] = []
    expected_sha = compute_deterministic_src_sha(repo_root)
    rel_upper = release_tag.upper()

    # 1. Core purity
    errors.extend(validate_core_purity(repo_root))

    # 2. Colab templates: AST, NEON overlay, SHA parity, Cell 0 banner
    for tpl_rel in (MODE_A_TEMPLATE, MODE_B_TEMPLATE):
        tpl_path = repo_root / tpl_rel
        if not tpl_path.is_file():
            errors.append(f"Missing template notebook: {tpl_rel}")
            continue
        errors.extend(validate_notebook_ast(tpl_path))
        errors.extend(validate_neon_weather_overlay(tpl_path))
        shas = _extract_expected_shas(tpl_path)
        if len(shas) < 2:
            errors.append(f"{tpl_rel}: expected >= 2 EXPECTED_SRC_SHA assignments, found {len(shas)}")
        for s in shas:
            if s != expected_sha:
                errors.append(f"{tpl_rel}: EXPECTED_SRC_SHA mismatch ({s[:12]} != {expected_sha[:12]})")
        c0 = _cell_source_text(json.loads(tpl_path.read_text(encoding="utf-8"))["cells"][0])
        if rel_upper not in c0 or expected_sha[:12] not in c0:
            errors.append(f"{tpl_rel}: Cell 0 missing {rel_upper} banner or SHA {expected_sha[:12]}")

    # 3. Tarball & generated V30 notebooks under dist/
    tar_path = repo_root / SRC_TARBALL_REL
    nb_dir = repo_root / V30_NOTEBOOKS_DIR_REL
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
            errors.append(f"Missing generated notebooks directory: {V30_NOTEBOOKS_DIR_REL}")
        else:
            seen_persist_dirs: set[str] = set()
            for variant in V30_VARIANTS:
                matches = sorted(nb_dir.glob(f"EcologyRSI_Colab_{rel_upper}_*_{variant.slug}.ipynb"))
                if len(matches) != 1:
                    errors.append(
                        f"{V30_NOTEBOOKS_DIR_REL}: expected exactly 1 notebook for {variant.slug}, found {len(matches)}"
                    )
                    continue
                nb_path = matches[0]
                errors.extend(validate_notebook_ast(nb_path))
                errors.extend(validate_neon_weather_overlay(nb_path))
                shas = _extract_expected_shas(nb_path)
                if len(shas) < 2 or any(s != expected_sha for s in shas):
                    errors.append(f"{nb_path.name}: EXPECTED_SRC_SHA mismatch vs {expected_sha[:12]}")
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
            if len(seen_persist_dirs) != len(V30_VARIANTS):
                errors.append(f"{V30_NOTEBOOKS_DIR_REL}: DRIVE_PERSIST_DIR must be unique per variant")

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify deterministic V30 Colab release artifacts.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--release", metavar="TAG", help="Generate/sync release artifacts (e.g. v30)")
    mode.add_argument("--check", action="store_true", help="Read-only verification of AST, overlay, SHA, and purity")
    parser.add_argument("--tag", default="v30", help="Release tag for --check (default: v30)")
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
