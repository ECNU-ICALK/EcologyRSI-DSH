"""V43 WS-3 tests: Mode A modules ownership/boilerplate/dead-module/pareto_modularize,
Track-2 custom artifact purity & black-box column-renaming invariance, TabPFN bridge SSoT,
antipatch false-positive elimination & invariance suppression, dead-code exp-gbdt pruning,
incumbent runtime error triage, and low-vCPU collect timeout scaling.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evolution.antipatch import analyze_patch_smells
from ecogym.evolution.evidence import collect_incumbent_runtime_errors, triage
from ecogym.evolution.evolver import (
    COLLECT_INSPECT_TIMEOUT_SECONDS,
    COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
    EvolverTools,
    _catalog_pretrained_ids_for_repo,
    _classify_acquired_resource_bridges,
    _sync_workspace_ownership,
    resolve_collect_inspect_timeout_seconds,
)
from ecogym.evolution.experience import extract_change_profile
from ecogym.harness import Harness, resolve
from ecogym.harness.modules import (
    is_scaffold_boilerplate_impl,
    scaffold_starter_impl,
)
from ecogym.kernel import clock
from ecogym.task.spec import Target
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

try:
    _LIVE_RUNTIME = discover_runtime()
except Exception:
    _LIVE_RUNTIME = None


def _dummy_runtime(root: Path) -> SimpleNamespace:
    py = root / "fake_python"
    if not py.exists():
        py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return SimpleNamespace(python=py, platform="darwin", sandbox="none")


def _ok_report(score: float, *, forecast_digest: str = "fd_1", seconds: float = 1.0) -> dict:
    return {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.05,
        "seconds": float(seconds),
        "errors": [],
        "cells": [],
        "origins": 20,
        "forecast_digest": forecast_digest,
    }


def _make_predictor_src(*, extra_lines: int = 0, import_mod: str | None = None, bias: float = 0.0) -> str:
    pad = "\n".join(f"_PAD_CONST_{i} = {i}" for i in range(max(0, extra_lines)))
    imp = f"from harness_modules.{import_mod} import run as _mod_run\n" if import_mod else ""
    call = "        _ = _mod_run([0.0, 1.0])\n" if import_mod else ""
    return (
        f"{imp}{pad}\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        pass\n"
        "    def forecast(self, history, future=None):\n"
        f"{call}"
        f"        return {{t: [{bias!r} for _ in self.spec['horizons']] for t in self.spec['targets']}}\n"
    )


def _write_real_module(
    root: Path,
    mod_id: str,
    *,
    scope: str = "predictor",
    kind: str = "transform",
    extra_lines: int = 0,
) -> None:
    mod_dir = root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "module.toml").write_text(
        'schema = "ecogym.module/1"\n'
        f'id = "{mod_id}"\n'
        "version = 1\n"
        f'kind = "{kind}"\n'
        f'scope = "{scope}"\n'
        f'summary = "Real reusable primitive {mod_id}"\n'
        'entrypoint = "impl:run"\n'
        "timeout_ms = 2000\n"
        "[contract]\n"
        'inputs = "numeric sequence"\n'
        'outputs = "stabilized sequence"\n'
        "deterministic = true\n"
        "causal = true\n"
        "domain_agnostic = true\n"
        "[attribution]\n"
        'root_cause_class = "scale_heterogeneity"\n'
        'mechanism = "Robust winsorized median stabilizer"\n'
        'generalization_scope = "Any continuous series"\n'
        'why_not_patch = "Pure numeric logic independent of column names"\n',
        encoding="utf-8",
    )
    pad = "\n".join(f"_MOD_HELPER_{i} = {i}" for i in range(max(0, extra_lines)))
    (mod_dir / "impl.py").write_text(
        f"{pad}\n"
        "def run(vals, clip_z=3.0):\n"
        "    clean = [float(v) for v in vals if v == v]\n"
        "    if not clean:\n"
        "        return 0.0\n"
        "    ordered = sorted(clean)\n"
        "    mid = ordered[len(ordered) // 2]\n"
        "    lo, hi = mid - float(clip_z), mid + float(clip_z)\n"
        "    clipped = [min(hi, max(lo, x)) for x in clean]\n"
        "    return sum(clipped) / len(clipped)\n",
        encoding="utf-8",
    )
    (mod_dir / "contract_test.py").write_text(
        "from impl import run\n"
        "assert abs(run([1.0, 2.0, 3.0]) - 2.0) < 1e-12\n"
        "assert run([]) == 0.0\n",
        encoding="utf-8",
    )


def _build_tools(
    root: Path,
    *,
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    bench: object | None = None,
    forbidden: tuple[str, ...] = (),
    runtime: object | None = None,
    model_context: object | None = None,
) -> tuple[EvolverTools, object]:
    b1 = bench or synthetic_bench(synthetic_task(id="syn:t0", dataset="g0"), frame=synthetic_frame(days=25, seed=11))
    inc = incumbent or resolve("seed")
    state_root = root / "state"
    work = state_root / "work"
    work.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copytree(inc.root, work / "candidates" / n)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    tools = EvolverTools(
        root=state_root,
        incumbent=inc,
        names=names,
        tag="v43",
        known={},
        smoke=b1,
        runtime=runtime if runtime is not None else _dummy_runtime(root),
        limits=Limits(),
        forbidden=forbidden,
        deadline=clock.now() + 600.0,
        usage=lambda: {},
        event=lambda _k, _p: None,
        generation=2,
        model_context=model_context,
    )
    return tools, b1


class TestV43WS3WorkspaceOwnershipAndBoilerplate(unittest.TestCase):
    """[P0 · RC-B] Workspace ownership/perms, boilerplate AST detection, dead-module rejection, pareto_modularize."""

    def test_sync_workspace_ownership_makes_readonly_writable_chowns_as_root_and_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            cand = work / "candidates" / "a"
            mod_dir = cand / "modules" / "my_mod"
            mod_dir.mkdir(parents=True)
            impl_f = mod_dir / "impl.py"
            impl_f.write_text("def run(x): return x\n", encoding="utf-8")
            outside = root / "outside.txt"
            outside.write_text("keep_readonly", encoding="utf-8")
            os.chmod(outside, 0o444)
            link_p = mod_dir / "evil_link.py"
            os.symlink(outside, link_p)
            os.chmod(impl_f, 0o444)
            os.chmod(mod_dir, 0o555)

            try:
                # 1) Non-root fixes read-only modes (0o755 dirs / 0o644 files) without touching symlink target
                with patch("os.chown") as mock_chown:
                    _sync_workspace_ownership(mod_dir, ref=work)
                self.assertEqual(stat.S_IMODE(os.lstat(mod_dir).st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(os.lstat(impl_f).st_mode), 0o644)
                self.assertEqual(stat.S_IMODE(os.lstat(outside).st_mode), 0o444)
                mock_chown.assert_not_called()

                # 2) Host root (euid=0) with non-root ref owner (1001, 1002)
                #    recursively chowns with follow_symlinks=False
                real_lstat = os.lstat
                work_keys = {os.path.normpath(os.fspath(work)), os.path.normpath(os.fspath(work.resolve()))}
                mod_parent = cand / "modules"
                mod_parent_keys = {
                    os.path.normpath(os.fspath(mod_parent)),
                    os.path.normpath(os.fspath(mod_parent.resolve())),
                }

                def _fake_lstat(p):
                    st = real_lstat(p)
                    norm = os.path.normpath(os.fspath(p))
                    if norm in work_keys:
                        return SimpleNamespace(st_uid=1001, st_gid=1002, st_mode=st.st_mode)
                    if norm in mod_parent_keys:
                        return SimpleNamespace(st_uid=0, st_gid=0, st_mode=st.st_mode)
                    return st

                chown_calls: list[tuple[Path, int, int, bool]] = []

                def _fake_chown(p, uid, gid, *, follow_symlinks=True):
                    chown_calls.append((Path(p), uid, gid, follow_symlinks))

                with (
                    patch("os.geteuid", return_value=0),
                    patch("os.lstat", side_effect=_fake_lstat),
                    patch("os.chown", side_effect=_fake_chown),
                ):
                    _sync_workspace_ownership(mod_dir, ref=work)

                chowned_paths = {p.resolve() for p, _u, _g, _f in chown_calls}
                self.assertIn((cand / "modules").resolve(), chowned_paths)
                self.assertIn(mod_dir.resolve(), chowned_paths)
                self.assertIn(impl_f.resolve(), chowned_paths)
                self.assertNotIn(outside.resolve(), chowned_paths)
                self.assertNotIn(link_p, {p for p, *_ in chown_calls})
                self.assertTrue(all(u == 1001 and g == 1002 and not fl for _, u, g, fl in chown_calls))
            finally:
                with patch("os.chmod", os.chmod):
                    os.chmod(mod_dir, 0o755)
                    os.chmod(outside, 0o644)

    def test_scaffold_module_and_reset_candidate_invoke_sync_workspace_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, _b1 = _build_tools(root, names=("a",))
            synced: list[tuple[Path, Path]] = []

            def _record_sync(path: Path, *, ref: Path) -> None:
                synced.append((Path(path), Path(ref)))
                _sync_workspace_ownership(path, ref=ref)

            with patch("ecogym.evolution.evolver._sync_workspace_ownership", side_effect=_record_sync):
                res = tools.scaffold_module(
                    candidate="a",
                    module_id="clean_anchor",
                    kind="calibrator",
                    scope="predictor",
                    root_cause_class="variance_overfit",
                    summary="Deterministic shrinkage helper",
                )
                self.assertTrue(res["ok"])
                tools.reset_candidate("a", "incumbent")

            self.assertGreaterEqual(len(synced), 2)
            self.assertEqual(synced[0][0], tools.work / "candidates" / "a" / "modules" / "clean_anchor")
            self.assertEqual(synced[0][1], tools.work)
            self.assertEqual(synced[-1][0], tools.work / "candidates" / "a")
            self.assertEqual(synced[-1][1], tools.work)

    def test_is_scaffold_boilerplate_impl_matches_starters_and_rejects_real_modules(self) -> None:
        # 1) All 3 canonical scaffold_module starter templates MUST return True
        for scope in ("audit_rule", "agent_tool", "shared", "predictor"):
            self.assertTrue(is_scaffold_boilerplate_impl(scaffold_starter_impl(scope)), scope)

        # 2) Trivial edits (comments, docstrings, whitespace, renamed identifiers, default knob tweak) -> True
        renamed_pred = textwrap.dedent(
            """\
            from __future__ import annotations
            # Custom docstring & comments only
            import numpy as npy

            def anchor_fn(xs, alpha=0.5):
                \"\"\"Renamed starter stub.\"\"\"
                a = npy.asarray(xs, dtype=float).ravel()
                fin = a[npy.isfinite(a)]
                if fin.size == 0:
                    return 0.0
                wt = max(0.0, min(1.0, float(alpha)))
                return float((1.0 - wt) * float(fin[-1]) + wt * float(npy.mean(fin)))
            """
        )
        self.assertTrue(is_scaffold_boilerplate_impl(renamed_pred))

        split_pred = textwrap.dedent(
            """\
            import numpy as np

            def run(vals, *, shrink=0.8):
                arr = np.asarray(vals, dtype=float).ravel()
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    return 0.0
                w = max(0.0, min(1.0, float(shrink)))
                last = float(finite[-1])
                mu = float(np.mean(finite))
                return float((1.0 - w) * last + w * mu)
            """
        )
        self.assertTrue(is_scaffold_boilerplate_impl(split_pred))

        renamed_audit = textwrap.dedent(
            """\
            def check_audit(s, sel, fpaths):
                out = []
                if isinstance(s, dict):
                    c = s.get("coverage")
                    if isinstance(c, (int, float)) and not isinstance(c, bool) and float(c) < 1.0:
                        out.append(f"low cov={float(c):.1%}")
                return out
            """
        )
        self.assertTrue(is_scaffold_boilerplate_impl(renamed_audit))

        # 3) Empty / syntax-error -> False
        self.assertFalse(is_scaffold_boilerplate_impl(""))
        self.assertFalse(is_scaffold_boilerplate_impl("def broken(:"))

        # 4) Real domain-generalized modules (segment_layout, panel_discovery, resid_boost, act_path) -> False
        real_modules = {
            "segment_layout": (
                "import numpy as np\n"
                "def resolve_segments(values, segment_id=None):\n"
                "    n = len(values)\n"
                "    if segment_id is None:\n"
                "        return [(0, n)]\n"
                "    bounds, start = [], 0\n"
                "    for i in range(1, n):\n"
                "        if segment_id[i] != segment_id[i - 1]:\n"
                "            bounds.append((start, i))\n"
                "            start = i\n"
                "    bounds.append((start, n))\n"
                "    return bounds\n"
            ),
            "panel_discovery": (
                "import numpy as np\n"
                "def run(mat):\n"
                "    arr = np.asarray(mat, dtype=float)\n"
                "    std = np.nanstd(arr, axis=0)\n"
                "    return {'active_cols': [int(i) for i, s in enumerate(std) if s > 1e-8]}\n"
            ),
            "resid_boost": (
                "import numpy as np\n"
                "def run(X, r, alpha=10.0):\n"
                "    X = np.asarray(X, dtype=float)\n"
                "    r = np.asarray(r, dtype=float)\n"
                "    a = X.T @ X + float(alpha) * np.eye(X.shape[1])\n"
                "    return np.linalg.solve(a, X.T @ r)\n"
            ),
            "act_path": (
                "import numpy as np\n"
                "def run(fut_win):\n"
                "    w = np.asarray(fut_win, dtype=float)\n"
                "    return {'cum': float(np.nansum(w)), 'peak': float(np.nanmax(w)) if w.size else 0.0}\n"
            ),
        }
        for name, src in real_modules.items():
            self.assertFalse(is_scaffold_boilerplate_impl(src), f"{name} must not be classified as boilerplate")

    def test_check_candidate_rejects_boilerplate_unused_module_and_exempts_pareto_modularize(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            inc_dir = root / "inc_big"
            shutil.copytree(seed.root, inc_dir)
            (inc_dir / "template" / "predictor.py").write_text(
                _make_predictor_src(extra_lines=520, bias=0.1), encoding="utf-8"
            )
            inc_h = Harness.load(inc_dir)
            tools, b1 = _build_tools(root, incumbent=inc_h, names=("a", "b", "c", "d"))
            inc_rep = {b1.task.id: _ok_report(0.25, forecast_digest="same_sig")}
            cand_diff_rep = {b1.task.id: _ok_report(0.26, forecast_digest="diff_sig")}

            # (a) Untouched scaffold_module boilerplate -> HARD REJECTED even if imported!
            tools.scaffold_module(
                candidate="a",
                module_id="stub_mod",
                kind="calibrator",
                scope="predictor",
                root_cause_class="variance_overfit",
                summary="Unedited starter stub",
            )
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                _make_predictor_src(extra_lines=400, import_mod="stub_mod", bias=0.2), encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_diff_rep),
            ):
                chk_a = tools.check_candidate("a")
            self.assertFalse(chk_a["ok"])
            self.assertTrue(any("boilerplate" in p or "样板" in p for p in chk_a["problems"]), chk_a["problems"])

            # (b) Real non-boilerplate newly added scope="predictor" module with 0 references -> HARD REJECTED!
            cand_b = tools.work / "candidates" / "b"
            _write_real_module(cand_b, "dead_mod", scope="predictor")
            (cand_b / "template" / "predictor.py").write_text(
                _make_predictor_src(extra_lines=400, bias=0.2), encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_diff_rep),
            ):
                chk_b = tools.check_candidate("b")
            self.assertFalse(chk_b["ok"])
            self.assertTrue(any("死模块" in p or "dead_mod" in p for p in chk_b["problems"]), chk_b["problems"])

            # (c) Genuine pareto_modularize (sig == inc_sig, active real
            #     predictor module, shrinks >= 15%) -> EXEMPT!
            cand_c = tools.work / "candidates" / "c"
            _write_real_module(cand_c, "active_mod", scope="predictor", extra_lines=40)
            (cand_c / "template" / "predictor.py").write_text(
                _make_predictor_src(extra_lines=400, import_mod="active_mod", bias=0.1), encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=inc_rep),
            ):
                chk_c = tools.check_candidate("c")
            self.assertTrue(chk_c["ok"], f"Genuine pareto_modularize should pass: {chk_c.get('problems')}")
            self.assertEqual(chk_c["status"], "proposed")
            self.assertTrue((chk_c.get("pareto_modularize") or {}).get("verified"))
            self.assertTrue(
                any("pareto_modularize" in w for w in (chk_c.get("warnings") or ())),
                chk_c.get("warnings"),
            )

            # (d) Identical sig == inc_sig WITHOUT sufficient shrinkage (520 -> 505, < 15% and < 100L) -> BLOCKED!
            cand_d = tools.work / "candidates" / "d"
            _write_real_module(cand_d, "tiny_mod", scope="predictor", extra_lines=5)
            (cand_d / "template" / "predictor.py").write_text(
                _make_predictor_src(extra_lines=505, import_mod="tiny_mod", bias=0.1), encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=inc_rep),
            ):
                chk_d = tools.check_candidate("d")
            self.assertFalse(chk_d["ok"])
            self.assertEqual(chk_d["status"], "duplicate")


class TestV43WS3Track2CustomInvarianceAndTabPFNBridge(unittest.TestCase):
    """[P0 · RC-C] Track-2 custom artifact purity + column-renaming invariance & [P0 · PF-2] TabPFN bridge SSoT."""

    def _multi_target_bench(self):
        rng = np.random.default_rng(17)
        episodes = []
        days = 30
        for ep_name, shift in (("A", 0.0), ("B", 1.2)):
            hours = np.arange(1_000_000, 1_000_000 + days * 24, dtype=np.int64)
            phase = 2 * np.pi * (hours % 24) / 24
            valve_delta = 10.0 + 4.0 * np.sin(phase) + rng.normal(0.0, 0.3, hours.size)
            sensor_gamma = 5.0 + 2.0 * np.cos(phase) + rng.normal(0.0, 0.2, hours.size)
            flux_alpha = 20.0 + shift + 0.4 * valve_delta + 0.2 * sensor_gamma + rng.normal(0.0, 0.2, hours.size)
            flux_beta = 12.0 - 0.5 * shift + 0.3 * valve_delta - 0.1 * sensor_gamma + rng.normal(0.0, 0.2, hours.size)
            episodes.append(
                (
                    ep_name,
                    hours,
                    {
                        "flux_alpha": flux_alpha,
                        "flux_beta": flux_beta,
                        "sensor_gamma": sensor_gamma,
                        "valve_delta": valve_delta,
                    },
                )
            )
        specs = {
            "flux_alpha": ColumnSpec("flux_alpha", "environment", "u"),
            "flux_beta": ColumnSpec("flux_beta", "environment", "u"),
            "sensor_gamma": ColumnSpec("sensor_gamma", "weather", "u"),
            "valve_delta": ColumnSpec("valve_delta", "action", "u"),
        }
        frame = Frame.build("mset", "1h", episodes, specs)
        task = synthetic_task(
            id="synth.multi@1",
            dataset="mset",
            targets=(Target("flux_alpha", 1.0), Target("flux_beta", 1.0)),
            horizons=(1, 2),
            exogenous_roles=("action", "weather"),
            fill_age={"action": 6, "weather": 6},
        )
        return synthetic_bench(task=task, frame=frame)

    def _mode_b_tools(self, root: Path, bench: object, *, forbidden: tuple[str, ...] = ("secret_task_tok",)):
        cfg = ModelToolsConfig(
            model_tools_enabled=True,
            model_training_enabled=True,
            model_pretrained_enabled=False,
            model_acquire_enabled=False,
            model_device="cpu",
            model_train_seconds=60.0,
            model_max_trains_per_gen=4,
        )
        ctx = ModelToolsContext(
            cfg,
            run_id="evo:v43_rc_c",
            artifacts=ArtifactStore(root / "arts"),
            train_budget_remaining=4,
        )
        tools, _ = _build_tools(
            root,
            names=("a",),
            bench=bench,
            forbidden=forbidden,
            runtime=_LIVE_RUNTIME if _LIVE_RUNTIME is not None else _dummy_runtime(root),
            model_context=ctx,
        )
        return tools, ctx

    def test_custom_trainer_and_model_def_purity_and_live_rename_invariance(self) -> None:
        if _LIVE_RUNTIME is None:
            self.skipTest("sandbox runtime unavailable")
        bench = self._multi_target_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, ctx = self._mode_b_tools(root, bench, forbidden=("secret_task_tok",))

            # 1) trainer_source.py with hardcoded target stems -> blocked BEFORE execution (dry_run & train)
            bad_trainer_stems = textwrap.dedent(
                """\
                TARGET_SLOTS = ["flux_alpha", "flux_beta"]
                STATE_SLOTS = ["sensor_gamma", "valve_delta"]
                """
            )
            (tools.work / "bad_stems_trainer.py").write_text(bad_trainer_stems, encoding="utf-8")
            dr_stems = tools.dry_run_custom_trainer("bad_stems_trainer.py")
            self.assertFalse(dr_stems["ok"])
            self.assertFalse(dr_stems.get("safe_for_inference", True))
            self.assertIn("trainer_source.py", dr_stems["error"])
            with self.assertRaises(ToolError) as cm_stems:
                tools.train_standalone_model("m_bad_stems", "custom_mlp", "bad_stems_trainer.py")
            self.assertIn("trainer_source.py", str(cm_stems.exception))
            self.assertEqual(ctx.train_budget_remaining, 4)

            # 2) trainer_source.py with forbidden term -> blocked
            (tools.work / "bad_forb_trainer.py").write_text(
                "TAG = 'secret_task_tok'\n", encoding="utf-8"
            )
            dr_forb = tools.dry_run_custom_trainer("bad_forb_trainer.py")
            self.assertFalse(dr_forb["ok"])
            self.assertFalse(dr_forb.get("safe_for_inference", True))
            self.assertIn("secret_task_tok", dr_forb["error"])

            # 3) trainer dynamically emits model_def.py that hardcodes column names from manifest -> caught by BOTH
            #    static model_def.py purity check AND black-box rename invariance!
            def _make_trainer_emitting(model_def_code: str) -> str:
                return (
                    "import argparse, json\n"
                    "from pathlib import Path\n"
                    "import numpy as np\n"
                    "p = argparse.ArgumentParser()\n"
                    "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                    "a = p.parse_args()\n"
                    "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
                    "np.savez(out / 'weights.npz', scale=np.array([0.5], dtype=np.float64))\n"
                    f"(out / 'model_def.py').write_text({model_def_code!r}, encoding='utf-8')\n"
                    "(out / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}), encoding='utf-8')\n"
                )

            # 3a) Exported model_def.py hardcodes single column lookup (evades >=2 stem static count)
            #     -> MUST be caught by black-box bijective column-renaming invariance test!
            sneaky_md = textwrap.dedent(
                """\
                import numpy as np
                def predict(weights_path, arrays, manifest, spec):
                    vals = np.asarray(arrays["values"], dtype=np.float64)
                    cols = [c["name"] if isinstance(c, dict) else str(c) for c in (spec.get("columns") or [])]
                    bonus = 5.0 if "flux_alpha" in cols else 0.0
                    base = float(np.nanmean(vals[:, 0])) + bonus
                    hs = list(spec.get("horizons") or [1])
                    return {t: [base + 0.01 * h for h in hs] for t in (spec.get("targets") or [])}
                """
            )
            (tools.work / "sneaky_trainer.py").write_text(
                _make_trainer_emitting(sneaky_md), encoding="utf-8"
            )
            dr_sneaky = tools.dry_run_custom_trainer("sneaky_trainer.py", control_blind=True)
            self.assertFalse(dr_sneaky["ok"], dr_sneaky)
            self.assertFalse(dr_sneaky.get("safe_for_inference", True))
            self.assertIn("schema_renaming_invariance", dr_sneaky["error"])
            with self.assertRaises(ToolError) as cm_sneaky:
                tools.train_standalone_model("m_sneaky", "custom_mlp", "sneaky_trainer.py", control_blind=True)
            self.assertIn("schema_renaming_invariance", str(cm_sneaky.exception))
            self.assertEqual(ctx.train_budget_remaining, 4)

            # 3b) Exported model_def.py dynamically dumps all target names from manifest -> caught by model_def purity!
            dump_trainer = textwrap.dedent(
                """\
                import argparse, json
                from pathlib import Path
                import numpy as np
                p = argparse.ArgumentParser()
                p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')
                a = p.parse_args()
                mf = json.loads((Path(a.data_dir) / 'manifest.json').read_text(encoding='utf-8'))
                t_slots = list(mf['tasks'][0]['spec']['targets'])
                out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
                np.savez(out / 'weights.npz', w=np.array([1.0]))
                code = (
                    'import numpy as np\\n'
                    f'TARGET_SLOTS = {t_slots!r}\\n'
                    'def predict(weights_path, arrays, manifest, spec):\\n'
                    '    v = float(np.nanmean(arrays["values"]))\\n'
                    '    return {t: [v for _ in spec["horizons"]] for t in TARGET_SLOTS}\\n'
                )
                (out / 'model_def.py').write_text(code, encoding='utf-8')
                (out / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}), encoding='utf-8')
                """
            )
            (tools.work / "dump_trainer.py").write_text(dump_trainer, encoding="utf-8")
            dr_dump = tools.dry_run_custom_trainer("dump_trainer.py", control_blind=True)
            self.assertFalse(dr_dump["ok"])
            self.assertFalse(dr_dump.get("safe_for_inference", True))
            self.assertIn("model_def.py", dr_dump["error"])

            # 4) Clean spec-driven model_def.py -> PASSES dry_run with rename_invariance_passed=True!
            clean_md = textwrap.dedent(
                """\
                import numpy as np
                def predict(weights_path, arrays, manifest, spec):
                    vals = np.asarray(arrays["values"], dtype=np.float64)
                    cols = [c["name"] if isinstance(c, dict) else str(c) for c in (spec.get("columns") or [])]
                    col_idx = {c: i for i, c in enumerate(cols)}
                    hs = list(spec.get("horizons") or [1])
                    out = {}
                    for ti, t in enumerate(spec.get("targets") or []):
                        ci = col_idx.get(t, ti)
                        series = vals[:, ci] if ci < vals.shape[1] else vals[:, 0]
                        last = float(series[-1]) if series.size else 0.0
                        out[t] = [last + 0.01 * h for h in hs]
                    return out
                """
            )
            (tools.work / "clean_trainer.py").write_text(_make_trainer_emitting(clean_md), encoding="utf-8")
            dr_clean = tools.dry_run_custom_trainer("clean_trainer.py", control_blind=True)
            self.assertTrue(dr_clean["ok"], dr_clean)
            cdr = dr_clean.get("contract_dry_run") or {}
            self.assertTrue(cdr.get("rename_invariance_passed"))
            self.assertLessEqual(float(cdr.get("max_rename_diff", 1.0)), 1e-6)

    def test_tabpfn_repo_never_emits_weights_sandbox_only_contradiction(self) -> None:
        # Even if MODEL_CATALOG["tabpfn_v2"].repo_id is None, _catalog_pretrained_ids_for_repo consults
        # acquire.classify_weight_execution_contract as SSoT and resolves ["tabpfn_v2"]!
        ids = _catalog_pretrained_ids_for_repo("Prior-Labs/TabPFN-v2-reg")
        self.assertIn("tabpfn_v2", ids)

        snap_ready = {
            "packages": [{"name": "tabpfn", "spec": "tabpfn==10.5.0"}],
            "models": [
                {
                    "repo_id": "Prior-Labs/TabPFN-v2-reg",
                    "local_path": "/tmp/tabpfn",
                    "capability_probe": {
                        "invocable_now": True,
                        "companion_importable": True,
                    },
                }
            ],
        }
        info = _classify_acquired_resource_bridges(snap_ready, model_context=None)
        mod_row = info["models"][0]
        self.assertEqual(mod_row["bridge_status"], "ecogym_models_unlocked")
        self.assertNotEqual(mod_row["bridge_status"], "weights_sandbox_only")
        self.assertIn("tabpfn_v2", info["ready_pretrained_ids"])
        self.assertNotIn("Prior-Labs/TabPFN-v2-reg", info["sandbox_only_weights"])

        # Without tabpfn package & without companion_importable -> ecogym_models_missing_package (not sandbox_only)
        snap_missing_pkg = {
            "packages": [],
            "models": [{"repo_id": "Prior-Labs/TabPFN-v2-reg", "local_path": "/tmp/tabpfn"}],
        }
        info_miss = _classify_acquired_resource_bridges(snap_missing_pkg, model_context=None)
        self.assertEqual(info_miss["models"][0]["bridge_status"], "ecogym_models_missing_package")


class TestV43WS3AntipatchExperienceEvidenceAndLowCpuCap(unittest.TestCase):
    """[P1 · RC-F] Antipatch FP + invariance suppression + dead-code exp-gbdt; [P1 · RC-G + PF-4] triage & cap."""

    def test_antipatch_suppresses_internal_dict_attr_and_unit_helper_false_positives(self) -> None:
        schema_tokens = (
            "inoculum_richness",
            "dilution_event",
            "culture_day",
            "chamber_temp_degc",
            "vapor_deficit_kpa",
            "gas_concentration_ppm",
            "outside_wind_speed",
        )
        clean_code = textwrap.dedent(
            """\
            import numpy as np

            def _unit_class(unit):
                u = str(unit or "").strip().lower()
                if "ppm" in u:
                    return "conc"
                if "degc" in u:
                    return "temp"
                if "kpa" in u:
                    return "press"
                if "m/s" in u:
                    return "wind"
                return "other"

            _SIGNS = {("conc", "conc"): 1, ("temp", "temp"): 1, ("temp", "press"): 1}
            _CLAMP = {"conc": 600.0, "temp": 20.0, "wind": 50.0, "press": 20.0}

            class Model:
                def _unit(self, col):
                    return _unit_class(self.meta.get(col, {}).get("unit"))

                def fit(self, vals, meta):
                    self.meta = meta
                    inoc = float(np.nanmean(vals))
                    res = {"wells": 4, "inoc": inoc, "rich": 2.0}
                    state = {"inoc": res["inoc"], "rich": res["rich"]}
                    if getattr(self, "_n_inoc", 0):
                        pass
                    if np.isfinite(state.get("rich", np.nan)):
                        pass
                    ac = self._unit("c0")
                    tc = self._unit("c1")
                    if ac == "conc" and tc != "conc":
                        return 0.0
                    if self._unit("c0") == "temp":
                        return _CLAMP.get("temp", 1.0)
                    return state["inoc"]
            """
        )
        smells = analyze_patch_smells(clean_code, path="template/predictor.py", schema_tokens=schema_tokens)
        hardcode = [s for s in smells if s.kind == "schema_token_hardcoding"]
        self.assertEqual(hardcode, [], f"Unexpected false positives: {hardcode}")

        # Genuine schema-token hardcoding MUST still be flagged!
        real_bad = textwrap.dedent(
            """\
            import re
            ROLE_TABLE = {"supply": r"inocul|dilut", "inoculum_richness": "agg"}
            def f(df, col):
                if re.search(r"inoculum_richness|dilution_event", col):
                    return df["inoculum_richness"]
                return 0.0
            """
        )
        bad_smells = [
            s
            for s in analyze_patch_smells(real_bad, path="template/predictor.py", schema_tokens=schema_tokens)
            if s.kind == "schema_token_hardcoding"
        ]
        self.assertGreaterEqual(len(bad_smells), 3, bad_smells)

    def test_evolver_suppresses_schema_token_hardcoding_only_when_invariance_probe_passes_strictly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hours = np.arange(1_000_000, 1_000_000 + 25 * 24, dtype=np.int64)
            sig = np.sin(2 * np.pi * (hours % 24) / 24)
            inv_frame = Frame.build(
                "g_inv",
                "1h",
                [("A", hours, {"flux_density": 10.0 + sig, "ctrl_x": sig})],
                {
                    "flux_density": ColumnSpec("flux_density", "environment", "u"),
                    "ctrl_x": ColumnSpec("ctrl_x", "action", "u"),
                },
            )
            b1 = synthetic_bench(
                synthetic_task(
                    id="syn.inv@1",
                    dataset="g_inv",
                    targets=(Target("flux_density", 1.0),),
                ),
                frame=inv_frame,
            )
            tools, _ = _build_tools(root, names=("a", "b"), bench=b1)
            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="fd_inc")}
            cand_rep = {b1.task.id: _ok_report(0.22, forecast_digest="fd_cand")}

            # Predictor triggers a schema_token_hardcoding advisory (`SPECIAL_COLS = ("flux_density",)`)
            # plus a non-schema smell (`silent_fallback_swallow`), while runtime invariance is controlled via mock.
            pred_src = textwrap.dedent(
                """\
                SPECIAL_COLS = ("flux_density",)
                class Predictor:
                    def __init__(self, spec):
                        self.spec = spec
                    def fit(self, history, future=None):
                        pass
                    def forecast(self, history, future=None):
                        try:
                            val = 0.2
                        except Exception:
                            val = 0.0
                        return {t: [val for _ in self.spec["horizons"]] for t in self.spec["targets"]}
                """
            )
            for nm in ("a", "b"):
                (tools.work / "candidates" / nm / "template" / "predictor.py").write_text(pred_src, encoding="utf-8")

            # (a) Strict invariance pass (max_abs_diff <= 1e-7) -> suppresses
            #     schema_token_hardcoding while keeping other smells
            with (
                patch("ecogym.evolution.evolver._has_usable_sandbox_runtime", return_value=True),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk_pass = tools.check_candidate("a")
            self.assertTrue(chk_pass["ok"], chk_pass.get("problems"))
            warns_pass = chk_pass.get("warnings") or []
            self.assertFalse(any("schema_token_hardcoding" in w for w in warns_pass), warns_pass)
            self.assertTrue(any("silent_fallback_swallow" in w for w in warns_pass), warns_pass)

            # (b) Invariance NOT run -> schema_token_hardcoding warning stays active!
            with (
                patch("ecogym.evolution.evolver._has_usable_sandbox_runtime", return_value=False),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk_norun = tools.check_candidate("b")
            warns_norun = chk_norun.get("warnings") or []
            self.assertTrue(any("schema_token_hardcoding" in w for w in warns_norun), warns_norun)

    def test_experience_ignores_dead_const_branches_and_unreferenced_gbdt_imports(self) -> None:
        dead_src = textwrap.dedent(
            """\
            import numpy as np
            try:
                from sklearn.ensemble import HistGradientBoostingRegressor
            except ImportError:
                HistGradientBoostingRegressor = None

            NONLINEAR = False
            USE_GBDT = False

            class Predictor:
                def fit(self, X, y):
                    w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y)
                    if NONLINEAR and HistGradientBoostingRegressor is not None:
                        self.tree = HistGradientBoostingRegressor(max_depth=4).fit(X, y)
                    if HistGradientBoostingRegressor is not None and USE_GBDT:
                        self.tree2 = HistGradientBoostingRegressor(max_depth=3).fit(X, y)
                    if False:
                        self.tree3 = HistGradientBoostingRegressor().fit(X, y)
                    self.w = w
            """
        )
        patch_txt = "\n".join(f"+{ln}" for ln in dead_src.splitlines())
        # 1) Patch-only mode (template_dir=None)
        prof_patch = extract_change_profile(
            [{"path": "template/predictor.py", "patch": patch_txt}],
            template_dir=None,
        )
        self.assertNotIn("gbdt", prof_patch["mechanism_tags"])
        self.assertNotIn("gbdt", prof_patch["model_families"])
        self.assertNotIn("gbdt", prof_patch["template_mechanisms"])
        self.assertIn("linear_ridge", prof_patch["template_mechanisms"])

        # 2) Full template_dir mode (including reversed operand order
        #    `HistGradientBoostingRegressor is not None and USE_GBDT`)
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "template"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "predictor.py").write_text(dead_src, encoding="utf-8")
            prof_tpl = extract_change_profile(
                [{"path": "template/predictor.py", "patch": patch_txt}],
                template_dir=tpl_dir,
            )
            self.assertNotIn("gbdt", prof_tpl["mechanism_tags"])
            self.assertNotIn("gbdt", prof_tpl["model_families"])
            self.assertNotIn("gbdt", prof_tpl["template_mechanisms"])
            self.assertIn("linear_ridge", prof_tpl["template_mechanisms"])

            # 3) Flipping NONLINEAR = True -> gbdt MUST be detected cleanly!
            live_src = dead_src.replace("NONLINEAR = False", "NONLINEAR = True")
            (tpl_dir / "predictor.py").write_text(live_src, encoding="utf-8")
            live_patch = "\n".join(f"+{ln}" for ln in live_src.splitlines())
            prof_live = extract_change_profile(
                [{"path": "template/predictor.py", "patch": live_patch}],
                template_dir=tpl_dir,
            )
            self.assertIn("gbdt", prof_live["template_mechanisms"])
            self.assertIn("gbdt", prof_live["model_families"])

    def test_evidence_triage_aggregates_incumbent_runtime_errors_without_leaking_hidden_text(self) -> None:
        inc_dig = "a1b2c3d4e5f6"
        other_dig = "f6e5d4c3b2a1"
        view = {
            "incumbent": inc_dig,
            "config": {},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        {"episode": "ep:inc_1", "harness": inc_dig, "task": "syn:t1", "status": "finished"},
                        {"episode": "ep:inc_2", "harness": inc_dig, "task": "syn:t2", "status": "finished"},
                        {"episode": "ep:agent_mod", "harness": inc_dig, "task": "syn:t1", "status": "finished"},
                        {"episode": "ep:other_h", "harness": other_dig, "task": "syn:t3", "status": "finished"},
                    ],
                }
            ],
        }
        records = {
            "ep:inc_1": {
                "episode": "ep:inc_1",
                "task_id": "syn:t1",
                "scored": {
                    "score": 0.26,
                    "status": "ok",
                    "start": True,
                    "errors": [
                        "ValueError: operands could not be broadcast with SECRET_HIDDEN_999 (29,) (30,)",
                        "ValueError: operands could not be broadcast with SECRET_HIDDEN_999 (29,) (30,)",
                    ],
                },
                "start": {"local": {"score": 0.25, "errors": ["ValueError: local shape mismatch"]}},
                "evaluations": [],
                "submissions": [],
                "finished": {},
            },
            "ep:inc_2": {
                "episode": "ep:inc_2",
                "task_id": "syn:t2",
                "scored": {
                    "score": 0.24,
                    "status": "ok",
                    "start": True,
                    "errors": ["IndexError: index 63 out of bounds HIDDEN_ROW_LEAK"],
                },
                "start": {"local": {"score": 0.24}},
                "evaluations": [],
                "submissions": [],
                "finished": {},
            },
            "ep:agent_mod": {
                "episode": "ep:agent_mod",
                "task_id": "syn:t1",
                "scored": {
                    "score": 0.27,
                    "status": "ok",
                    "start": False,
                    "errors": ["ZeroDivisionError: agent edit only"],
                },
                "start": {"local": {"score": 0.25}},
                "evaluations": [],
                "submissions": [{"n": 1, "accepted": True}],
                "finished": {},
            },
            "ep:other_h": {
                "episode": "ep:other_h",
                "task_id": "syn:t3",
                "scored": {
                    "score": 0.20,
                    "status": "ok",
                    "start": True,
                    "errors": ["KeyError: old incumbent error"],
                },
                "start": {"local": {"score": 0.20}},
                "evaluations": [],
                "submissions": [],
                "finished": {},
            },
        }
        agg = collect_incumbent_runtime_errors(view, records)
        self.assertEqual(agg["total_errors"], 4)
        self.assertEqual(agg["affected_episodes"], 2)
        kinds = {row["kind"]: row["count"] for row in agg["errors"]}
        self.assertEqual(kinds, {"ValueError": 3, "IndexError": 1})
        self.assertNotIn("ZeroDivisionError", kinds)
        self.assertNotIn("KeyError", kinds)

        triage_md = triage(view, records, {inc_dig: "inc", other_dig: "old"})
        self.assertIn("Incumbent Runtime Errors", triage_md)
        self.assertIn("`ValueError`", triage_md)
        self.assertIn("`IndexError`", triage_md)
        # Strict anti-leakage check: hidden exception message details MUST NEVER appear in triage.md!
        self.assertNotIn("SECRET_HIDDEN_999", triage_md)
        self.assertNotIn("HIDDEN_ROW_LEAK", triage_md)
        self.assertNotIn("ZeroDivisionError", triage_md)

    def test_low_vcpu_collect_inspect_timeout_scales_gently_without_breaking_fast_tests(self) -> None:
        # High vCPU host -> unchanged base cap even with long screen runtime
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True, cpu_count=8, observed_screen_seconds=500.0
            ),
            COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
        )
        # Low vCPU host (<=4) WITHOUT slow screen runtime -> unchanged base cap (preserves fast-test budgets)
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True, cpu_count=2, observed_screen_seconds=12.0
            ),
            COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
        )
        # Low vCPU host (<=4) WITH slow screen runtime (>=90s) ->
        # scales gently (360s -> 540s Mode B; 240s -> 360s Mode A)
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True, cpu_count=2, observed_screen_seconds=180.0
            ),
            540.0,
        )
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=False, cpu_count=4, observed_screen_seconds=120.0
            ),
            360.0,
        )
        self.assertEqual(COLLECT_INSPECT_TIMEOUT_SECONDS, 240.0)
        self.assertEqual(COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS, 360.0)

        # Instance method reads _max_screen_call_seconds cleanly
        with tempfile.TemporaryDirectory() as tmp:
            tools, _b1 = _build_tools(Path(tmp), names=("a",))
            tools._max_screen_call_seconds = 150.0
            with patch("os.cpu_count", return_value=2):
                self.assertEqual(tools._collect_inspect_timeout_seconds(), 360.0)
            tools._max_screen_call_seconds = 5.0
            with patch("os.cpu_count", return_value=2):
                self.assertEqual(tools._collect_inspect_timeout_seconds(), 240.0)


if __name__ == "__main__":
    unittest.main()
