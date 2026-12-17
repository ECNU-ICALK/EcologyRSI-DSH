"""Layering is enforced: a module may import only from its own layer or below."""

from __future__ import annotations

import ast
import re
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "ecogym"
LAYERS = ["kernel", "data", "task", "protocol", "solvers", "evaluation", "harness", "episodes", "evolution",
          "arena", "agents", "surface"]
SURFACE = {"cli", "report", "__main__", "service", "web"}
DOMAIN_TERMS = (
    "air_temperature", "relative_humidity", "co2", "greenhouse", "agc_", "cucumber", "tomato",
    "microcosm", "dilution_next_1d", "log_synwsp",
)
# Stealth domain-specific and historical single-template leaks forbidden in core (non-domains/) layers.
HIDDEN_LEAK_TERMS = (
    # Greenhouse / meteorology / biology leaks
    "vpd", "dewpoint", "vapor_pressure", "n_uninoculated",
    "extinct species", "zero-gated extinct", "日变化爬坡", "晨昏切换",
    # Historical single-template / variable-name AST leaks
    "PROFILE_SHRINK", "_pick_exog", "EXOG_HINTS", "_simulate_hint_selector", "runpos",
)
_BOUNDARY_ONLY_TERMS = frozenset({"vpd"})


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    if term.lower() in _BOUNDARY_ONLY_TERMS:
        return re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", re.IGNORECASE)
    return re.compile(re.escape(term), re.IGNORECASE)


def find_term_violations(
    root: Path,
    terms: Sequence[str],
    *,
    patterns: Sequence[str] = ("*.py", "*.md"),
    exempt_roots: Sequence[str] = ("domains",),
) -> list[str]:
    """Scan non-exempt files under ``root`` and report ``<relative>:<line>: <term>`` violations."""

    compiled = [(term, _compile_term_pattern(term)) for term in terms]
    exempt = frozenset(exempt_roots)
    seen_paths: set[Path] = set()
    files: list[Path] = []
    for pattern in patterns:
        for path in sorted(root.rglob(pattern)):
            if path in seen_paths or not path.is_file():
                continue
            seen_paths.add(path)
            relative = path.relative_to(root)
            if relative.parts and relative.parts[0] in exempt:
                continue
            files.append(path)
    files.sort(key=lambda p: p.relative_to(root).as_posix())

    problems: list[str] = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            for term, rx in compiled:
                if rx.search(line):
                    problems.append(f"{relative}:{lineno}: {term}")
    return problems


def layer_of(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "ecogym" or len(parts) == 1:
        return None
    head = parts[1]
    if head in SURFACE:
        return "surface"
    if head == "domains":
        return "domains"
    return head if head in LAYERS else None


def imports(path: Path) -> list[str]:
    module = "ecogym." + ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
    package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                found.append(".".join([*base, node.module] if node.module else base))
            elif node.module:
                found.append(node.module)
    return found


class LayerTests(unittest.TestCase):
    def test_no_upward_imports(self):
        problems = []
        for path in ROOT.rglob("*.py"):
            own = layer_of("ecogym." + ".".join(path.relative_to(ROOT).with_suffix("").parts))
            if own in (None, "domains", "surface"):
                continue
            for target in imports(path):
                other = layer_of(target)
                if other == "domains":
                    problems.append(f"{path.relative_to(ROOT)} imports a domain pack ({target})")
                elif other == "surface" or (other in LAYERS and LAYERS.index(other) > LAYERS.index(own)):
                    problems.append(f"{path.relative_to(ROOT)} ({own}) imports {target} ({other})")
        self.assertEqual(problems, [])

    def test_framework_code_names_no_domain(self):
        problems = find_term_violations(ROOT, DOMAIN_TERMS, patterns=("*.py", "*.md"))
        self.assertEqual(problems, [])

    def test_framework_code_has_no_hidden_leaks(self):
        problems = find_term_violations(ROOT, HIDDEN_LEAK_TERMS, patterns=("*.py", "*.md", "*.js"))
        self.assertEqual(
            problems,
            [],
            "Stealth domain or historical-template leaks detected in core layers:\n  "
            + "\n  ".join(problems),
        )

    def test_hidden_leak_scanner_reports_file_line_and_exempts_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "domains" / "custom").mkdir(parents=True)
            (root / "domains" / "custom" / "expert.py").write_text(
                "vpd = compute_dewpoint(vapor_pressure)\n# n_uninoculated extinct species\n",
                encoding="utf-8",
            )
            (root / "evolution").mkdir(parents=True)
            (root / "evolution" / "bad.py").write_text(
                "ok_word = 'avpdx'\n"
                "x = compute_vpd(1.0)\n"
                "PROFILE_SHRINK = 0.2\n"
                "hint = '日变化爬坡'\n",
                encoding="utf-8",
            )
            hits = find_term_violations(root, HIDDEN_LEAK_TERMS, patterns=("*.py", "*.md", "*.js"))
            self.assertEqual(
                hits,
                [
                    "evolution/bad.py:2: vpd",
                    "evolution/bad.py:3: PROFILE_SHRINK",
                    "evolution/bad.py:4: 日变化爬坡",
                ],
            )


if __name__ == "__main__":
    unittest.main()
