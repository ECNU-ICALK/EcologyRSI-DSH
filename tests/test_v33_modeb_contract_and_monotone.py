"""V33 Cluster 2 Mode B regression suite: canonical HF cache keying, execution contract,
per-column known-future monotone head compilation, control_blind decoupling, and multi-scale
regime partitioning.

Pure-Python/NumPy tests always execute on the host venv (`make test`). Real PyTorch tests
execute against the discovered torch-enabled Python binary (e.g. ``py310`` or current Python
when ``torch`` is installed) so structural monotonicity, ``control_blind=True``, and
multi-scale PyTorch SafeTensors partitioning are verified end-to-end on real neural models.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acq
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models import worker_main as wm

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "src" / "ecogym" / "episodes" / "models"


def _find_torch_python() -> Path | None:
    candidates: list[Path] = []
    env_py = os.environ.get("ECOGYM_TEST_TORCH_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py).expanduser())
    candidates.append(Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
    candidates.append(Path(sys.executable))
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
        except OSError:
            continue
        if cand == Path(sys.executable):
            try:
                import torch  # type: ignore[import-not-found]  # noqa: F401

                return cand
            except Exception:
                continue
        try:
            proc = subprocess.run(
                [str(cand), "-c", "import torch, safetensors"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                return cand
        except Exception:
            continue
    return None


def _run_torch_snippet(code: str, *, timeout: int = 120) -> dict[str, Any]:
    torch_py = _find_torch_python()
    if torch_py is None:
        raise unittest.SkipTest("No torch + safetensors Python environment available")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(MODELS_DIR)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [str(torch_py), "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Torch worker subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise AssertionError(f"No JSON payload in subprocess stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def _make_fake_hf_snapshot(local_dir: Path, *, weight_bytes: bytes = b"\x01" * 256) -> tuple[bool, str]:
    (local_dir / "config.json").write_text('{"model_type": "test_tsfm", "hidden_size": 32}\n', encoding="utf-8")
    (local_dir / "model.safetensors").write_bytes(weight_bytes)
    return True, ""


def _payload_to_seq_arrays(payload: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    if "tasks" in payload:
        for idx, tid in enumerate(sorted(payload["tasks"])):
            entry = payload["tasks"][tid]
            arrays[f"history_{idx}"] = np.asarray(entry["values"], dtype=np.float64)
            if entry.get("fit_future") is not None:
                arrays[f"future_{idx}"] = np.asarray(entry["fit_future"], dtype=np.float64)
        return arrays
    histories = payload["histories"]
    futures = payload.get("futures")
    for idx, h in enumerate(histories):
        arrays[f"history_{idx}"] = np.asarray(h, dtype=np.float64)
        if futures is not None and idx < len(futures) and futures[idx] is not None:
            arrays[f"future_{idx}"] = np.asarray(futures[idx], dtype=np.float64)
    return arrays


def _make_mc2_synthetic_item(
    *,
    n_rows: int = 96,
    horizons: tuple[int, ...] = (1, 2, 3),
    seed: int = 7,
    adversarial_corr: bool = True,
) -> dict[str, Any]:
    """Build synthetic multi-target prefix item with 5 distinct known-future env/control covariates.

    When ``adversarial_corr=True``, observational correlations deliberately oppose the declared
    causal signs so an unconstrained model would flip signs while a structurally monotone head
    MUST strictly obey every declared ``+1`` / ``-1`` / ``0`` sign.
    """

    rng = np.random.default_rng(seed)
    max_h = max(horizons)
    t_idx = np.arange(n_rows, dtype=np.float64)

    dilution = (rng.random(n_rows) < 0.25).astype(np.float64)
    phosphorus = np.clip(50.0 + 30.0 * np.sin(t_idx * 0.25) + rng.normal(0, 5.0, n_rows), 5.0, 100.0)
    nd_filter = np.clip(0.3 + 0.5 * rng.random(n_rows), 0.0, 1.0)
    temp_c = 22.0 + 4.0 * np.cos(t_idx * 0.2) + rng.normal(0, 0.8, n_rows)
    neutral_ctrl = rng.normal(0.0, 1.0, n_rows)
    past_obs = np.sin(t_idx * 0.15) + rng.normal(0, 0.1, n_rows)

    sgn = -1.0 if adversarial_corr else 1.0
    bio_a = np.zeros(n_rows, dtype=np.float64)
    bio_b = np.zeros(n_rows, dtype=np.float64)
    bio_a[0] = 5.0
    bio_b[0] = 4.0
    for i in range(1, n_rows):
        bio_a[i] = (
            0.75 * bio_a[i - 1]
            + 1.2
            + sgn * (-0.8 * dilution[i] + 0.015 * phosphorus[i] - 0.6 * nd_filter[i] - 0.08 * temp_c[i])
            + 0.4 * neutral_ctrl[i]
            + rng.normal(0, 0.05)
        )
        bio_b[i] = (
            0.72 * bio_b[i - 1]
            + 1.1
            + sgn * (-0.6 * dilution[i] + 0.012 * phosphorus[i] - 0.5 * nd_filter[i] - 0.06 * temp_c[i])
            - 0.35 * neutral_ctrl[i]
            + rng.normal(0, 0.05)
        )

    cols = [
        "bio_a",
        "bio_b",
        "past_obs",
        "dilution_event",
        "phosphorus_wc_pct",
        "nd_filter_level",
        "temperature_c",
        "neutral_ctrl",
    ]
    fcols = [
        "dilution_event",
        "phosphorus_wc_pct",
        "nd_filter_level",
        "temperature_c",
        "neutral_ctrl",
    ]
    hist = np.column_stack([bio_a, bio_b, past_obs, dilution, phosphorus, nd_filter, temp_c, neutral_ctrl])
    fut_raw = np.column_stack([dilution, phosphorus, nd_filter, temp_c, neutral_ctrl])
    fut_3d = np.zeros((n_rows, max_h, fut_raw.shape[1]), dtype=np.float64)
    for i in range(n_rows):
        for k in range(max_h):
            src = min(n_rows - 1, i + 1 + k)
            fut_3d[i, k, :] = fut_raw[src, :]

    spec: dict[str, Any] = {
        "task": "ctrl_synth_v2",
        "step": "1d",
        "targets": ["bio_a", "bio_b"],
        "horizons": list(horizons),
        "season_steps": 1,
        "columns": [
            {"name": "bio_a", "role": "target"},
            {"name": "bio_b", "role": "target"},
            {"name": "past_obs", "role": "state"},
            {"name": "dilution_event", "role": "action"},
            {"name": "phosphorus_wc_pct", "role": "env_control"},
            {"name": "nd_filter_level", "role": "env_control"},
            {"name": "temperature_c", "role": "environment"},
            {"name": "neutral_ctrl", "role": "action"},
        ],
        "known_future_columns": list(fcols),
        "known_future_specs": [
            {"name": "dilution_event", "role": "action"},
            {"name": "phosphorus_wc_pct", "role": "env_control"},
            {"name": "nd_filter_level", "role": "env_control"},
            {"name": "temperature_c", "role": "environment"},
            {"name": "neutral_ctrl", "role": "action"},
        ],
        "probes": [
            {
                "name": "dilution_drop_a",
                "target": "bio_a",
                "column": "dilution_event",
                "expected_sign": -1,
                "condition_column": "inoc_a_frac",
                "condition_gt": 0.0,
            },
            {
                "name": "dilution_drop_b",
                "target": "bio_b",
                "column": "dilution_event",
                "expected_sign": -1,
                "condition_column": "inoc_b_frac",
                "condition_gt": 0.0,
            },
            # Conditional zero-invariance probe MUST NOT override active dilution_event=-1!
            {
                "name": "uninoculated_a_invariance",
                "target": "bio_a",
                "column": "dilution_event",
                "expected_sign": 0,
                "condition_column": "inoc_a_frac",
                "condition_eq": 0.0,
            },
            {
                "name": "phosphorus_boost_a",
                "target": "bio_a",
                "column": "phosphorus_wc_pct",
                "expected_sign": 1,
            },
            {
                "name": "phosphorus_boost_b",
                "target": "bio_b",
                "column": "phosphorus_wc_pct",
                "expected_sign": 1,
            },
            {
                "name": "nd_filter_shade_a",
                "target": "bio_a",
                "column": "nd_filter_level",
                "expected_sign": -1,
            },
            {
                "name": "nd_filter_shade_b",
                "target": "bio_b",
                "column": "nd_filter_level",
                "expected_sign": -1,
            },
            {
                "name": "temp_stress_a",
                "target": "bio_a",
                "column": "temperature_c",
                "expected_sign": -1,
            },
            {
                "name": "temp_stress_b",
                "target": "bio_b",
                "column": "temperature_c",
                "expected_sign": -1,
            },
            # Unconditional neutral probe -> masked (exact 0 sensitivity)
            {
                "name": "neutral_ctrl_zero_a",
                "target": "bio_a",
                "column": "neutral_ctrl",
                "expected_sign": 0,
            },
            {
                "name": "neutral_ctrl_zero_b",
                "target": "bio_b",
                "column": "neutral_ctrl",
                "expected_sign": 0,
            },
        ],
    }
    return {
        "task_id": "ctrl_synth_v2",
        "values": hist,
        "columns": cols,
        "fit_future": fut_3d,
        "future_columns": fcols,
        "spec": spec,
        "step": "1d",
    }


def _make_cd1_multiscale_items(seed: int = 19) -> list[dict[str, Any]]:
    """Build heterogeneous multi-scale suite mimicking CD1: 1h (h=1,6,24) + 1d (h=1,2,3)."""

    rng = np.random.default_rng(seed)

    n_h = 160
    th = np.arange(n_h, dtype=np.float64)
    ext_temp = 15.0 + 8.0 * np.sin(2.0 * np.pi * th / 24.0)
    heat_set = 20.0 + 2.0 * np.cos(2.0 * np.pi * th / 24.0)
    t_air = 18.0 + 0.35 * ext_temp + 0.25 * heat_set + rng.normal(0, 0.15, n_h)
    rh = 70.0 - 0.8 * (t_air - 20.0) + rng.normal(0, 0.3, n_h)
    hist_h = np.column_stack([t_air, rh, ext_temp, heat_set])
    fut_h_raw = np.column_stack([ext_temp, heat_set])
    fut_h = np.zeros((n_h, 24, 2), dtype=np.float64)
    for i in range(n_h):
        for k in range(24):
            fut_h[i, k, :] = fut_h_raw[min(n_h - 1, i + 1 + k), :]
    spec_h = {
        "task": "hourly_climate",
        "step": "1h",
        "targets": ["air_temp", "rel_humidity"],
        "horizons": [1, 6, 24],
        "season_steps": 24,
        "columns": [
            {"name": "air_temp", "role": "target"},
            {"name": "rel_humidity", "role": "target"},
            {"name": "ext_temp", "role": "environment"},
            {"name": "heat_setpoint", "role": "action"},
        ],
        "known_future_columns": ["ext_temp", "heat_setpoint"],
        "known_future_specs": [
            {"name": "ext_temp", "role": "environment"},
            {"name": "heat_setpoint", "role": "action"},
        ],
    }

    n_d = 90
    td = np.arange(n_d, dtype=np.float64)
    nutrients = 40.0 + 15.0 * np.sin(td * 0.3)
    dilute = (rng.random(n_d) < 0.2).astype(np.float64)
    sp_a = 3.0 + 0.04 * nutrients - 0.5 * dilute + rng.normal(0, 0.08, n_d)
    sp_b = 2.5 + 0.03 * nutrients - 0.4 * dilute + rng.normal(0, 0.08, n_d)
    hist_d = np.column_stack([sp_a, sp_b, nutrients, dilute])
    fut_d_raw = np.column_stack([nutrients, dilute])
    fut_d = np.zeros((n_d, 3, 2), dtype=np.float64)
    for i in range(n_d):
        for k in range(3):
            fut_d[i, k, :] = fut_d_raw[min(n_d - 1, i + 1 + k), :]
    spec_d = {
        "task": "daily_culture",
        "step": "1d",
        "targets": ["sp_a", "sp_b"],
        "horizons": [1, 2, 3],
        "season_steps": 1,
        "columns": [
            {"name": "sp_a", "role": "target"},
            {"name": "sp_b", "role": "target"},
            {"name": "nutrients", "role": "environment"},
            {"name": "dilute", "role": "action"},
        ],
        "known_future_columns": ["nutrients", "dilute"],
        "known_future_specs": [
            {"name": "nutrients", "role": "environment"},
            {"name": "dilute", "role": "action"},
        ],
    }

    return [
        {
            "task_id": "hourly_climate",
            "values": hist_h,
            "columns": ["air_temp", "rel_humidity", "ext_temp", "heat_setpoint"],
            "fit_future": fut_h,
            "future_columns": ["ext_temp", "heat_setpoint"],
            "spec": spec_h,
            "step": "1h",
        },
        {
            "task_id": "daily_culture",
            "values": hist_d,
            "columns": ["sp_a", "sp_b", "nutrients", "dilute"],
            "fit_future": fut_d,
            "future_columns": ["nutrients", "dilute"],
            "spec": spec_d,
            "step": "1d",
        },
    ]


class TestV33CanonicalHFCacheKeying(unittest.TestCase):
    """Cluster 2.1: Canonical (repo_id, resolved_revision) cache keying & registry reconciliation."""

    def test_unpinned_then_pinned_same_sha_reuses_without_split_registry_keys(self) -> None:
        sha = "1d952420abcdef1234567890"
        download_calls: list[dict[str, Any]] = []

        def fake_info(repo_id, *, revision, allow_patterns, ignore_patterns, model_python):
            del repo_id, revision, allow_patterns, ignore_patterns, model_python
            return {"sha": sha, "estimated_bytes": 1024, "files_count": 2}

        def fake_dl(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
            download_calls.append({"repo_id": repo_id, "revision": revision, "local_dir": str(local_dir)})
            return _make_fake_hf_snapshot(local_dir)

        fake_probe_proc = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps(
                {
                    "importable": True,
                    "version": "2.5.0",
                    "loader_matched": True,
                    "loader_symbol": "TimesFM_2p5_200M_torch",
                    "xreg_available": True,
                    "device": "cpu",
                    "cuda_available": False,
                    "cuda_sm": None,
                }
            )
            + "\n",
            stderr="",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acquired_models"
            with (
                mock.patch.object(acq, "_fetch_hf_model_info", side_effect=fake_info),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=fake_dl),
                mock.patch.object(acq, "_run_subprocess_bounded", return_value=(fake_probe_proc, False, False)),
            ):
                r1 = acq.download_model_weights("google/timesfm-2.5-200m-pytorch", root=root)
                self.assertTrue(r1["ok"], r1)
                self.assertFalse(r1["cached"])
                self.assertEqual(r1["canonical_key"], f"google/timesfm-2.5-200m-pytorch@{sha}")
                self.assertEqual(len(download_calls), 1)

                r2 = acq.download_model_weights(
                    "google/timesfm-2.5-200m-pytorch",
                    revision=sha,
                    root=root,
                )
                self.assertTrue(r2["ok"], r2)
                self.assertTrue(r2["cached"])
                self.assertEqual(r2["local_path"], r1["local_path"])
                self.assertEqual(r2["canonical_key"], r1["canonical_key"])
                self.assertEqual(len(download_calls), 1)

                r3 = acq.download_model_weights(
                    "google/timesfm-2.5-200m-pytorch",
                    revision="main",
                    root=root,
                )
                self.assertTrue(r3["ok"], r3)
                self.assertTrue(r3["cached"])
                self.assertEqual(r3["local_path"], r1["local_path"])
                self.assertEqual(len(download_calls), 1)

            reg = acq.AcquiredResourceRegistry(root)
            models = reg.list_models()
            self.assertEqual(len(models), 1, f"Split registry entries found: {models}")
            self.assertEqual(models[0]["canonical_key"], f"google/timesfm-2.5-200m-pytorch@{sha}")
            self.assertIsNotNone(reg.get_model("google/timesfm-2.5-200m-pytorch"))
            self.assertIsNotNone(reg.get_model("google/timesfm-2.5-200m-pytorch", revision=sha))
            self.assertIsNotNone(reg.get_model("google/timesfm-2.5-200m-pytorch", revision="main"))
            self.assertIsNotNone(reg.get_model("Google/TimesFM-2.5-200M-PyTorch"))

    def test_pinned_then_unpinned_online_and_offline_reuses_cleanly(self) -> None:
        sha = "9a8b7c6d5e4f3210"
        download_calls: list[str] = []

        def fake_dl(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
            download_calls.append(f"{repo_id}@{revision}")
            return _make_fake_hf_snapshot(local_dir)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acquired_models"
            with (
                mock.patch.object(
                    acq,
                    "_fetch_hf_model_info",
                    return_value={"sha": sha, "estimated_bytes": 512, "files_count": 2},
                ),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=fake_dl),
            ):
                r1 = acq.download_model_weights("acme/tsfm-base", revision=sha, root=root)
                self.assertTrue(r1["ok"])
                self.assertFalse(r1["cached"])
                self.assertEqual(len(download_calls), 1)

                r2 = acq.download_model_weights("acme/tsfm-base", root=root)
                self.assertTrue(r2["ok"])
                self.assertTrue(r2["cached"])
                self.assertEqual(r2["local_path"], r1["local_path"])
                self.assertEqual(len(download_calls), 1)

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", return_value=None),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=fake_dl),
            ):
                r3 = acq.download_model_weights("acme/tsfm-base", root=root)
                self.assertTrue(r3["ok"])
                self.assertTrue(r3["cached"])
                self.assertEqual(r3["local_path"], r1["local_path"])
                self.assertEqual(len(download_calls), 1)

            reg = acq.AcquiredResourceRegistry(root)
            self.assertEqual(len(reg.list_models()), 1)

    def test_distinct_sha_and_distinct_globs_do_not_falsely_reuse(self) -> None:
        download_calls: list[dict[str, Any]] = []

        def fake_info(repo_id, *, revision, allow_patterns, ignore_patterns, model_python):
            del repo_id, allow_patterns, ignore_patterns, model_python
            return {
                "sha": "bbbb22223333" if revision == "v2" else "aaaa11110000",
                "estimated_bytes": 512,
                "files_count": 2,
            }

        def fake_dl(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
            download_calls.append({"revision": revision, "allow": allow_patterns})
            return _make_fake_hf_snapshot(local_dir)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acquired_models"
            with (
                mock.patch.object(acq, "_fetch_hf_model_info", side_effect=fake_info),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=fake_dl),
            ):
                r1 = acq.download_model_weights("acme/multi-rev", allow_patterns=["*.json"], root=root)
                self.assertFalse(r1["cached"])
                r2 = acq.download_model_weights("acme/multi-rev", allow_patterns=["*.safetensors"], root=root)
                self.assertFalse(r2["cached"])
                r3 = acq.download_model_weights("acme/multi-rev", revision="v2", root=root)
                self.assertFalse(r3["cached"])
                self.assertNotEqual(r3["local_path"], r2["local_path"])
                self.assertEqual(len(download_calls), 3)

    def test_legacy_split_registry_reconciles_and_worker_resolves_case_insensitively(self) -> None:
        sha = "1d952420deadbeef"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acquired_models"
            snap_dir = root / "google__timesfm-2.5-200m-pytorch"
            snap_dir.mkdir(parents=True)
            _make_fake_hf_snapshot(snap_dir)
            legacy_reg = {
                "schema": acq.ACQUIRED_REGISTRY_SCHEMA,
                "updated_at": "2026-01-01T00:00:00+00:00",
                "packages": {},
                "models": {
                    "google/timesfm-2.5-200m-pytorch": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "revision": "main",
                        "resolved_revision": sha,
                        "local_path": str(snap_dir),
                        "rel_path": snap_dir.name,
                        "size_bytes": 300,
                        "size_mb": 0.0,
                        "files_count": 2,
                        "downloaded_at": "2026-01-01T00:00:00+00:00",
                    },
                    f"google/timesfm-2.5-200m-pytorch@{sha}": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "revision": sha,
                        "resolved_revision": sha,
                        "local_path": str(snap_dir),
                        "rel_path": snap_dir.name,
                        "size_bytes": 300,
                        "size_mb": 0.0,
                        "files_count": 2,
                        "downloaded_at": "2026-01-01T00:05:00+00:00",
                    },
                },
            }
            (root / "registry.json").write_text(json.dumps(legacy_reg, indent=2), encoding="utf-8")

            reg = acq.AcquiredResourceRegistry(root)
            reconciled = reg.reconcile_models()
            self.assertEqual(len(reconciled), 1)
            self.assertEqual(len(reg.list_models()), 1)
            entry = reg.get_model("google/timesfm-2.5-200m-pytorch", revision=sha)
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry["canonical_key"], f"google/timesfm-2.5-200m-pytorch@{sha}")

            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(root)}):
                src_lower = wm._resolve_acquired_hf_source("google/timesfm-2.5-200m-pytorch")
                src_mixed = wm._resolve_acquired_hf_source("Google/TimesFM-2.5-200M-PyTorch")
                self.assertEqual(Path(src_lower).resolve(), snap_dir.resolve())
                self.assertEqual(Path(src_mixed).resolve(), snap_dir.resolve())


class TestV33AcquisitionExecutionContract(unittest.TestCase):
    """Cluster 2.2: Verified execution contracts, unbridged package gating & post-acquire probes."""

    def test_package_execution_contract_classification(self) -> None:
        c_chronos = acq.classify_package_execution_contract("chronos-forecasting>=2.0")
        self.assertEqual(c_chronos["bridge_kind"], "builtin_pretrained")
        self.assertTrue(c_chronos["predictor_invocable"])
        self.assertIn("chronos2_cov", c_chronos["model_ids"])
        self.assertIn("chronos_bolt", c_chronos["model_ids"])
        self.assertIn("forecast_tsfm", c_chronos["ecogym_models_api"])

        c_timesfm = acq.classify_package_execution_contract("timesfm[torch]")
        self.assertEqual(c_timesfm["bridge_kind"], "builtin_pretrained")
        self.assertEqual(c_timesfm["model_ids"], ["timesfm25"])

        c_lgbm = acq.classify_package_execution_contract("lightgbm>=4.0")
        self.assertEqual(c_lgbm["bridge_kind"], "builtin_tabular")
        self.assertTrue(c_lgbm["predictor_invocable"])

        c_ptk = acq.classify_package_execution_contract("pytabkit")
        self.assertEqual(c_ptk["bridge_kind"], "builtin_tabular")
        self.assertEqual(c_ptk["model_ids"], ["tabm", "realmlp"])

        c_torch = acq.classify_package_execution_contract("torch")
        self.assertEqual(c_torch["bridge_kind"], "builtin_sequence")
        self.assertTrue(c_torch["predictor_invocable"])

        c_onnx = acq.classify_package_execution_contract("onnxruntime>=1.18")
        self.assertEqual(c_onnx["bridge_kind"], "sandbox_worker_callable")
        self.assertFalse(c_onnx["predictor_invocable"])
        self.assertTrue(c_onnx["requires_sandbox_py_wrapper"])

        for unbridged_spec in ("GreenLight==2.0.7", "neuralforecast==3.4.1"):
            c_unb = acq.classify_package_execution_contract(unbridged_spec)
            self.assertEqual(c_unb["bridge_kind"], "unbridged_model_python")
            self.assertFalse(c_unb["predictor_invocable"])
            self.assertIsNone(c_unb["ecogym_models_api"])
            self.assertTrue(c_unb["requires_sandbox_py_wrapper"])
            self.assertTrue(c_unb["warning"])

    def test_install_model_package_warn_gate_reject_gate_and_sandbox_py_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acquired_models"
            fake_venv = Path(tmp) / "fake_venv"
            (fake_venv / "bin").mkdir(parents=True)
            fake_py = fake_venv / "bin" / "python"
            fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)

            sub_calls: list[list[str]] = []

            def fake_sub(cmd, *, timeout, cancel=None, env=None):
                del timeout, cancel, env
                sub_calls.append(list(cmd))
                return (
                    subprocess.CompletedProcess(args=cmd, returncode=0, stdout='{"ok": true}\n', stderr=""),
                    False,
                    False,
                )

            with (
                mock.patch.object(acq, "_run_subprocess_bounded", side_effect=fake_sub),
                mock.patch.object(acq, "_probe_dist_versions", return_value={"greenlight": "2.0.7"}),
                mock.patch.object(
                    acq,
                    "smoke_check_installed_packages",
                    return_value={"status": "passed", "imported": ["greenlight"], "failed": []},
                ),
            ):
                # 1) Hard reject when allow_unbridged=False and sandbox_py is NOT declared (0 pip calls!).
                rej = acq.install_model_package(
                    ["GreenLight==2.0.7"],
                    model_python=fake_py,
                    root=root,
                    reason="try external physics library",
                    allow_unbridged=False,
                )
                self.assertFalse(rej["ok"])
                self.assertTrue(rej["rejected_unbridged"])
                self.assertEqual(rej["unbridged_packages"], ["greenlight"])
                self.assertEqual(rej["execution_contract"]["bridge_kind"], "unbridged_model_python")
                self.assertEqual(len(sub_calls), 0, "Rejected unbridged package must never invoke pip!")

                # 2) Default warn-gate installs cleanly and surfaces explicit bridge_warning + contract.
                warn_res = acq.install_model_package(
                    ["GreenLight==2.0.7"],
                    model_python=fake_py,
                    root=root,
                    reason="experimental physics pkg",
                )
                self.assertTrue(warn_res["ok"], warn_res)
                self.assertEqual(warn_res["unbridged_packages"], ["greenlight"])
                self.assertTrue(warn_res.get("bridge_warning"))
                self.assertTrue(warn_res.get("warning"))
                self.assertEqual(warn_res["execution_contract"]["bridge_kind"], "unbridged_model_python")
                self.assertGreater(len(sub_calls), 0)

                reg = acq.AcquiredResourceRegistry(root)
                pkgs = reg.list_packages()
                self.assertEqual(len(pkgs), 1)
                self.assertEqual(pkgs[0]["execution_contract"]["bridge_kind"], "unbridged_model_python")

                # 3) Explicit sandbox_py_intended=True (or reason mentioning sandbox_py) passes strict gate!
                sub_calls.clear()
                ok_sp = acq.install_model_package(
                    ["GreenLight==2.0.7"],
                    model_python=fake_py,
                    root=root,
                    reason="custom sandbox_py model_def.py trainer",
                    allow_unbridged=False,
                )
                self.assertTrue(ok_sp["ok"], ok_sp)
                self.assertTrue(ok_sp["package_contracts"]["greenlight"]["sandbox_py_declared"])
                self.assertGreater(len(sub_calls), 0)

    def test_weight_execution_contract_and_post_acquire_capability_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap"
            snap.mkdir()
            _make_fake_hf_snapshot(snap)

            p_ch2 = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(
                    {
                        "importable": True,
                        "version": "2.2.2",
                        "loader_matched": True,
                        "loader_symbol": "Chronos2Pipeline",
                        "xreg_available": None,
                        "device": "cuda",
                        "cuda_available": True,
                        "cuda_sm": [8, 9],
                    }
                )
                + "\n",
                stderr="",
            )
            with mock.patch.object(acq, "_run_subprocess_bounded", return_value=(p_ch2, False, False)):
                probe_ch2 = acq.probe_acquired_weights_contract(
                    "amazon/chronos-2", snap, model_python=sys.executable
                )
            self.assertEqual(probe_ch2["bridge_kind"], "builtin_pretrained")
            self.assertTrue(probe_ch2["invocable_now"])
            self.assertTrue(probe_ch2["supports_known_future_covariates"])
            self.assertEqual(probe_ch2["loader_symbol"], "Chronos2Pipeline")
            self.assertIsNone(probe_ch2["warning"])

            p_bolt = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(
                    {
                        "importable": True,
                        "version": "2.2.2",
                        "loader_matched": True,
                        "loader_symbol": "ChronosBoltPipeline",
                        "xreg_available": None,
                        "device": "cpu",
                        "cuda_available": False,
                        "cuda_sm": None,
                    }
                )
                + "\n",
                stderr="",
            )
            with mock.patch.object(acq, "_run_subprocess_bounded", return_value=(p_bolt, False, False)):
                probe_bolt = acq.probe_acquired_weights_contract(
                    "amazon/chronos-bolt-small", snap, model_python=sys.executable
                )
            self.assertTrue(probe_bolt["invocable_now"])
            self.assertFalse(probe_bolt["supports_known_future_covariates"])
            self.assertIn("univariate-only", str(probe_bolt["warning"]).lower())

            p_tfm_noxreg = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(
                    {
                        "importable": True,
                        "version": "2.0.0",
                        "loader_matched": True,
                        "loader_symbol": "TimesFM_2p5_200M_torch",
                        "xreg_available": False,
                        "device": "cuda",
                        "cuda_available": True,
                        "cuda_sm": [8, 9],
                    }
                )
                + "\n",
                stderr="",
            )
            with mock.patch.object(acq, "_run_subprocess_bounded", return_value=(p_tfm_noxreg, False, False)):
                probe_tfm = acq.probe_acquired_weights_contract(
                    "google/timesfm-2.5-200m-pytorch", snap, model_python=sys.executable
                )
            self.assertTrue(probe_tfm["invocable_now"])
            self.assertFalse(probe_tfm["xreg_available"])
            self.assertFalse(probe_tfm["supports_known_future_covariates"])

            p_t4 = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(
                    {
                        "importable": True,
                        "version": "2.0.0",
                        "loader_matched": True,
                        "loader_symbol": "load_model",
                        "xreg_available": None,
                        "device": "cuda",
                        "cuda_available": True,
                        "cuda_sm": [7, 5],
                    }
                )
                + "\n",
                stderr="",
            )
            with mock.patch.object(acq, "_run_subprocess_bounded", return_value=(p_t4, False, False)):
                probe_t4 = acq.probe_acquired_weights_contract(
                    "NX-AI/TiRex-2", snap, model_python=sys.executable
                )
            self.assertFalse(probe_t4["device_compatible"])
            self.assertFalse(probe_t4["invocable_now"])
            self.assertIn("cuda_sm_below_8_0", probe_t4["blocking_reasons"])

            with mock.patch.object(acq, "_run_subprocess_bounded") as m_sub:
                probe_unk = acq.probe_acquired_weights_contract(
                    "acme/custom-unbridged", snap, model_python=sys.executable
                )
                self.assertEqual(m_sub.call_count, 0)
            self.assertEqual(probe_unk["bridge_kind"], "unbridged_model_python")
            self.assertFalse(probe_unk["invocable_now"])
            self.assertTrue(probe_unk["warning"])

    def test_worker_chronos_fallback_tsfm_covariate_flag_and_probe_rpc(self) -> None:
        # 1) _load_chronos falls back from BaseChronosPipeline to ChronosBoltPipeline with local_files_only=True
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            local_dir = acq_root / "amazon__chronos-bolt-small"
            local_dir.mkdir(parents=True)
            _make_fake_hf_snapshot(local_dir)
            calls: list[tuple[str, str, dict[str, Any]]] = []

            class _FailingBase:
                @staticmethod
                def from_pretrained(src, **kw):
                    calls.append(("BaseChronosPipeline", str(src), dict(kw)))
                    raise ValueError("unsupported model_type")

            class _WorkingBolt:
                @staticmethod
                def from_pretrained(src, **kw):
                    calls.append(("ChronosBoltPipeline", str(src), dict(kw)))
                    return {"loaded_from": str(src), "kw": kw}

            fake_chronos = type(
                "FakeChronos",
                (),
                {
                    "BaseChronosPipeline": _FailingBase,
                    "ChronosBoltPipeline": _WorkingBolt,
                },
            )()
            fake_torch = type("FakeTorch", (), {"float32": "f32", "bfloat16": "bf16"})()

            wm._MODEL_CACHE.clear()
            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"chronos": fake_chronos, "torch": fake_torch}),
            ):
                loaded = wm._load_chronos("amazon/chronos-bolt-small", "cpu")
            wm._MODEL_CACHE.clear()
            self.assertEqual(Path(loaded["loaded_from"]).resolve(), local_dir.resolve())
            self.assertTrue(loaded["kw"].get("local_files_only"))
            self.assertEqual(calls[0][0], "BaseChronosPipeline")
            self.assertEqual(calls[1][0], "ChronosBoltPipeline")

        # 2) _run_tsfm_batch surfaces covariates_supported / covariates_ignored cleanly
        windows = np.linspace(1.0, 20.0, 32).reshape(1, 32, 1)
        fut = np.ones((1, 3, 2), dtype=np.float64)
        with (
            mock.patch.object(wm, "_load_chronos", return_value=object()),
            mock.patch.object(
                wm,
                "_call_chronos_bolt_chunk",
                side_effect=lambda pipe, arrs, max_h, bs: np.full((len(arrs), max_h), 21.0, dtype=np.float64),
            ),
        ):
            _preds, guard_info = wm._run_tsfm_batch(
                "chronos_bolt",
                windows,
                {"targets": ["y"], "horizons": [1, 2, 3]},
                device="cpu",
                params={},
                future_covariates=fut,
            )
        self.assertFalse(guard_info["covariates_supported"])
        self.assertTrue(guard_info["covariates_ignored"])

        # 3) Worker RPC op="probe_acquired_weights" verifies local snapshot + loader + covariate capability
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            ch2_dir = acq_root / "amazon__chronos-2"
            ch2_dir.mkdir(parents=True)
            _make_fake_hf_snapshot(ch2_dir)
            unk_dir = acq_root / "acme__unbridged-rpc-test"
            unk_dir.mkdir(parents=True)
            _make_fake_hf_snapshot(unk_dir)
            fake_ch2 = type("FakeChronos2", (), {"Chronos2Pipeline": object})()
            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"chronos": fake_ch2}),
            ):
                resp_ch2 = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "amazon/chronos-2"},
                    "cpu",
                )
                resp_unk = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "acme/unbridged-rpc-test"},
                    "cpu",
                )
            self.assertTrue(resp_ch2["ok"], resp_ch2)
            self.assertTrue(resp_ch2["local_found"])
            self.assertEqual(resp_ch2["bridge_kind"], "builtin_pretrained")
            self.assertTrue(resp_ch2["loader_matched"])
            self.assertEqual(resp_ch2["loader_symbol"], "Chronos2Pipeline")
            self.assertTrue(resp_ch2["supports_known_future_covariates"])

            self.assertFalse(resp_unk["ok"], resp_unk)
            self.assertTrue(resp_unk["local_found"])
            self.assertEqual(resp_unk["bridge_kind"], "unbridged_model_python")
            self.assertFalse(resp_unk["loader_matched"])


class TestV33PerColumnMonotonicityAndControlBlind(unittest.TestCase):
    """Cluster 2.3: Per-column known-future metadata, probe sign compilation, monotone heads & control_blind."""

    def test_future_channel_metadata_and_mc2_probe_sign_compilation(self) -> None:
        item = _make_mc2_synthetic_item(n_rows=72, seed=5)
        spec = item["spec"]

        # 1) Infer sign policy directly from MC2-style probes (conditional expected_sign=0 MUST NOT mask!)
        inferred_pol, _inferred_mask = sf.infer_sequence_sign_policy_from_specs([spec])
        self.assertEqual(inferred_pol["bio_a"]["dilution_event"], "negative")
        self.assertEqual(inferred_pol["bio_b"]["dilution_event"], "negative")
        self.assertEqual(inferred_pol["bio_a"]["phosphorus_wc_pct"], "positive")
        self.assertEqual(inferred_pol["bio_a"]["nd_filter_level"], "negative")
        self.assertEqual(inferred_pol["bio_a"]["temperature_c"], "negative")
        self.assertEqual(inferred_pol["bio_a"]["neutral_ctrl"], "masked")

        # Contradictory signs across two tasks are left unconstrained rather than mis-compiled.
        spec_conflict = {
            "probes": [
                {"target": "bio_a", "column": "temperature_c", "expected_sign": 1},
            ]
        }
        pol_conf, _ = sf.infer_sequence_sign_policy_from_specs([spec, spec_conflict])
        self.assertNotIn("temperature_c", pol_conf.get("bio_a", {}))

        # 2) build_sequence_train_payload emits exact per-column future_channel_metadata (multivariate)
        payload, used_ci, schema = sf.build_sequence_train_payload([item])
        self.assertFalse(used_ci)
        ch_meta = schema["future_channel_metadata"]
        self.assertEqual(len(ch_meta), 5)
        self.assertEqual([m["source_column"] for m in ch_meta], spec["known_future_columns"])
        self.assertTrue(all(m["identity_preserved"] for m in ch_meta))
        self.assertEqual([m["channel_index"] for m in ch_meta], [0, 1, 2, 3, 4])
        self.assertEqual(payload["spec"]["future_channel_metadata"], ch_meta)

        # Compiled monotonicity matrix via future_channel_metadata matches exact (n_fut=5, n_targets=2)
        comp_mono, comp_ok = sf.compile_sequence_action_policy(
            ["bio_a", "bio_b"],
            payload["spec"]["known_future_columns"],
            future_specs=payload["spec"]["known_future_specs"],
            action_policy=payload["spec"]["action_policy"],
            control_mask=payload["spec"].get("control_mask"),
            future_channel_metadata=ch_meta,
        )
        self.assertTrue(comp_ok)
        self.assertEqual(
            comp_mono,
            [
                [-1, -1],  # dilution_event
                [1, 1],    # phosphorus_wc_pct
                [-1, -1],  # nd_filter_level
                [-1, -1],  # temperature_c
                [0, 0],    # neutral_ctrl (masked)
            ],
        )

        # 3) Channel-independent role-3D path ALSO preserves per-column metadata & strips wildcard policy cols
        payload_ci, used_ci2, schema_ci = sf.build_sequence_train_payload(
            [item],
            feature_schema={"channel_independent": True},
            action_policy={"*": {"temperature_c": -1, "dilution_event": -1}},
        )
        self.assertTrue(used_ci2)
        ci_meta = schema_ci["future_channel_metadata"]
        self.assertEqual(len(ci_meta), len(payload_ci["spec"]["known_future_columns"]))
        self.assertTrue(any("temperature_c" in m["source_columns"] for m in ci_meta))
        self.assertTrue(any("dilution_event" in m["source_columns"] for m in ci_meta))
        self.assertTrue(schema_ci["strip_action_from_exog"])

    def test_builtin_ridge_mlp_monotone_and_control_blind_pure_numpy(self) -> None:
        item = _make_mc2_synthetic_item(n_rows=96, seed=13, adversarial_corr=True)
        hist = item["values"]
        fut_3d = item["fit_future"]
        spec = item["spec"]
        payload, _ci, schema = sf.build_sequence_train_payload([item])

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "art_mono"
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_multivariate",
                _payload_to_seq_arrays(payload),
                art_dir,
                device="cpu",
                config={
                    "lookback": 16,
                    "future_channel_metadata": schema["future_channel_metadata"],
                    "action_policy": payload["spec"]["action_policy"],
                    "feature_schema": schema,
                },
                seed=13,
                spec=payload["spec"],
            )
            self.assertTrue(res["action_policy_enforced"], res)
            manifest = {
                "trainer": "builtin_ridge_mlp",
                "kind": "sequence_multivariate",
                "config": res["config"],
                "spec": payload["spec"],
                "feature_schema": schema,
            }

            # Verify strict directional monotonicity for ALL 5 covariates x 2 targets!
            base_fut = fut_3d[-1].copy()
            base_out, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history": hist, "future": base_fut},
                device="cpu",
                spec=spec,
                history_columns=item["columns"],
                future_columns=item["future_columns"],
            )
            base_p = np.asarray(base_out["forecasts"], dtype=np.float64)

            expected_signs = [
                ("dilution_event", 0, -1),
                ("phosphorus_wc_pct", 1, +1),
                ("nd_filter_level", 2, -1),
                ("temperature_c", 3, -1),
                ("neutral_ctrl", 4, 0),
            ]
            for name, ci, sgn in expected_signs:
                pert = base_fut.copy()
                pert[:, ci] += 25.0
                pert_out, _ = wm._predict_from_artifact(
                    Path(res["weights_path"]),
                    manifest,
                    {"history": hist, "future": pert},
                    device="cpu",
                    spec=spec,
                    history_columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                delta = np.asarray(pert_out["forecasts"], dtype=np.float64) - base_p
                if sgn > 0:
                    self.assertTrue(np.all(delta >= -1e-9), f"{name} violated +1 monotonicity: {delta}")
                elif sgn < 0:
                    self.assertTrue(np.all(delta <= 1e-9), f"{name} violated -1 monotonicity: {delta}")
                else:
                    self.assertLessEqual(float(np.max(np.abs(delta))), 1e-12, f"{name} leaked: {delta}")

            # control_blind=True (mixed action+env): actions MUST have EXACT 0 sensitivity!
            cb_payload, _cb_ci, cb_schema = sf.build_sequence_train_payload(
                [item], feature_schema={"control_blind": True}
            )
            self.assertEqual(cb_payload["spec"]["known_future_columns"], ["temperature_c"])

            art_cb = Path(tmp) / "art_cb"
            res_cb = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_multivariate",
                _payload_to_seq_arrays(cb_payload),
                art_cb,
                device="cpu",
                config={
                    "lookback": 16,
                    "control_blind": True,
                    "feature_schema": cb_schema,
                },
                seed=13,
                spec=cb_payload["spec"],
            )
            cb_manifest = {
                "trainer": "builtin_ridge_mlp",
                "kind": "sequence_multivariate",
                "config": res_cb["config"],
                "spec": cb_payload["spec"],
                "feature_schema": cb_schema,
            }
            cb_base_out, _ = wm._predict_from_artifact(
                Path(res_cb["weights_path"]),
                cb_manifest,
                {"history": hist, "future": base_fut},
                device="cpu",
                spec=spec,
                history_columns=item["columns"],
                future_columns=item["future_columns"],
            )
            cb_base = np.asarray(cb_base_out["forecasts"], dtype=np.float64)
            pert_act = base_fut.copy()
            pert_act[:, 0] += 50.0  # dilution_event
            pert_act[:, 1] += 50.0  # phosphorus_wc_pct
            pert_act[:, 2] += 50.0  # nd_filter_level
            pert_act[:, 4] += 50.0  # neutral_ctrl
            cb_pert_out, _ = wm._predict_from_artifact(
                Path(res_cb["weights_path"]),
                cb_manifest,
                {"history": hist, "future": pert_act},
                device="cpu",
                spec=spec,
                history_columns=item["columns"],
                future_columns=item["future_columns"],
            )
            cb_pert = np.asarray(cb_pert_out["forecasts"], dtype=np.float64)
            self.assertEqual(float(np.max(np.abs(cb_pert - cb_base))), 0.0)

            # Action-only task with control_blind=True omits all futures cleanly and serves with 0 sensitivity.
            spec_act_only = {
                "task": "act_only",
                "step": "1d",
                "targets": ["bio_a", "bio_b"],
                "horizons": [1, 2, 3],
                "columns": [
                    {"name": "bio_a", "role": "target"},
                    {"name": "bio_b", "role": "target"},
                    {"name": "past_obs", "role": "state"},
                    {"name": "dilution_event", "role": "action"},
                ],
                "known_future_columns": ["dilution_event"],
                "known_future_specs": [{"name": "dilution_event", "role": "action"}],
            }
            item_ao = {
                "task_id": "act_only",
                "values": hist[:, :4],
                "columns": ["bio_a", "bio_b", "past_obs", "dilution_event"],
                "fit_future": fut_3d[:, :, :1],
                "future_columns": ["dilution_event"],
                "spec": spec_act_only,
                "step": "1d",
            }
            cb_ao, _ao_ci, cb_ao_schema = sf.build_sequence_train_payload(
                [item_ao], feature_schema={"control_blind": True}
            )
            self.assertIsNone(cb_ao["tasks"]["act_only"].get("fit_future"))
            self.assertTrue(cb_ao_schema["control_blind_omitted_future"])

            art_ao = Path(tmp) / "art_cb_ao"
            res_ao = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_multivariate",
                _payload_to_seq_arrays(cb_ao),
                art_ao,
                device="cpu",
                config={
                    "lookback": 16,
                    "control_blind": True,
                    "feature_schema": cb_ao_schema,
                },
                seed=13,
                spec=cb_ao["spec"],
            )
            ao_manifest = {
                "trainer": "builtin_ridge_mlp",
                "kind": "sequence_multivariate",
                "config": res_ao["config"],
                "spec": cb_ao["spec"],
                "feature_schema": cb_ao_schema,
            }
            ao_out1, _ = wm._predict_from_artifact(
                Path(res_ao["weights_path"]),
                ao_manifest,
                {"history": hist[:, :4], "future": fut_3d[-1, :, :1]},
                device="cpu",
                spec=spec_act_only,
                history_columns=item_ao["columns"],
                future_columns=["dilution_event"],
            )
            ao_out2, _ = wm._predict_from_artifact(
                Path(res_ao["weights_path"]),
                ao_manifest,
                {"history": hist[:, :4], "future": fut_3d[-1, :, :1] + 99.0},
                device="cpu",
                spec=spec_act_only,
                history_columns=item_ao["columns"],
                future_columns=["dilution_event"],
            )
            ao_p1 = np.asarray(ao_out1["forecasts"], dtype=np.float64)
            ao_p2 = np.asarray(ao_out2["forecasts"], dtype=np.float64)
            self.assertEqual(float(np.max(np.abs(ao_p2 - ao_p1))), 0.0)

    def test_real_pytorch_dlinear_itransformer_realmlp_monotone_and_control_blind(self) -> None:
        result = _run_torch_snippet(
            """
            import json, tempfile
            from pathlib import Path
            import numpy as np
            import sequence_features as sf
            import worker_main as wm

            rng = np.random.default_rng(23)
            n = 110
            t = np.arange(n, dtype=np.float64)
            dilution = (rng.random(n) < 0.25).astype(np.float64)
            phos = np.clip(50.0 + 25.0 * np.sin(t * 0.25) + rng.normal(0, 4.0, n), 5.0, 100.0)
            nd = np.clip(0.3 + 0.5 * rng.random(n), 0.0, 1.0)
            temp = 22.0 + 3.5 * np.cos(t * 0.2) + rng.normal(0, 0.5, n)
            neut = rng.normal(0.0, 1.0, n)
            obs = np.sin(t * 0.15) + rng.normal(0, 0.1, n)

            bio_a = np.zeros(n, dtype=np.float64)
            bio_b = np.zeros(n, dtype=np.float64)
            bio_a[0], bio_b[0] = 5.0, 4.0
            for i in range(1, n):
                da = 0.8 * dilution[i] - 0.015 * phos[i] + 0.6 * nd[i] + 0.08 * temp[i] + 0.4 * neut[i]
                db = 0.6 * dilution[i] - 0.012 * phos[i] + 0.5 * nd[i] + 0.06 * temp[i] - 0.35 * neut[i]
                bio_a[i] = 0.75 * bio_a[i - 1] + 1.2 + da
                bio_b[i] = 0.72 * bio_b[i - 1] + 1.1 + db

            cols = [
                "bio_a", "bio_b", "obs",
                "dilution_event", "phosphorus_wc_pct", "nd_filter_level", "temperature_c", "neutral_ctrl",
            ]
            fcols = [
                "dilution_event", "phosphorus_wc_pct", "nd_filter_level", "temperature_c", "neutral_ctrl",
            ]
            hist = np.column_stack([bio_a, bio_b, obs, dilution, phos, nd, temp, neut])
            fraw = np.column_stack([dilution, phos, nd, temp, neut])
            fut3 = np.zeros((n, 3, 5), dtype=np.float64)
            for i in range(n):
                for k in range(3):
                    fut3[i, k, :] = fraw[min(n - 1, i + 1 + k), :]

            spec = {
                "task": "mc2_torch",
                "step": "1d",
                "targets": ["bio_a", "bio_b"],
                "horizons": [1, 2, 3],
                "season_steps": 1,
                "columns": [
                    {"name": "bio_a", "role": "target"},
                    {"name": "bio_b", "role": "target"},
                    {"name": "obs", "role": "state"},
                    {"name": "dilution_event", "role": "action"},
                    {"name": "phosphorus_wc_pct", "role": "env_control"},
                    {"name": "nd_filter_level", "role": "env_control"},
                    {"name": "temperature_c", "role": "environment"},
                    {"name": "neutral_ctrl", "role": "action"},
                ],
                "known_future_columns": list(fcols),
                "known_future_specs": [
                    {"name": "dilution_event", "role": "action"},
                    {"name": "phosphorus_wc_pct", "role": "env_control"},
                    {"name": "nd_filter_level", "role": "env_control"},
                    {"name": "temperature_c", "role": "environment"},
                    {"name": "neutral_ctrl", "role": "action"},
                ],
                "probes": [
                    {
                        "target": "bio_a", "column": "dilution_event",
                        "expected_sign": -1, "condition_column": "inoc_a", "condition_gt": 0.0,
                    },
                    {
                        "target": "bio_b", "column": "dilution_event",
                        "expected_sign": -1, "condition_column": "inoc_b", "condition_gt": 0.0,
                    },
                    {
                        "target": "bio_a", "column": "dilution_event",
                        "expected_sign": 0, "condition_column": "inoc_a", "condition_eq": 0.0,
                    },
                    {"target": "bio_a", "column": "phosphorus_wc_pct", "expected_sign": 1},
                    {"target": "bio_b", "column": "phosphorus_wc_pct", "expected_sign": 1},
                    {"target": "bio_a", "column": "nd_filter_level", "expected_sign": -1},
                    {"target": "bio_b", "column": "nd_filter_level", "expected_sign": -1},
                    {"target": "bio_a", "column": "temperature_c", "expected_sign": -1},
                    {"target": "bio_b", "column": "temperature_c", "expected_sign": -1},
                    {"target": "bio_a", "column": "neutral_ctrl", "expected_sign": 0},
                    {"target": "bio_b", "column": "neutral_ctrl", "expected_sign": 0},
                ],
            }

            item = {
                "task_id": "mc2_torch",
                "values": hist,
                "columns": cols,
                "fit_future": fut3,
                "future_columns": fcols,
                "spec": spec,
                "step": "1d",
            }
            payload, _ci, schema = sf.build_sequence_train_payload([item])
            t0_entry = payload["tasks"]["mc2_torch"]
            seq_arrays = {
                "history_0": np.asarray(t0_entry["values"], dtype=np.float64),
                "future_0": np.asarray(t0_entry["fit_future"], dtype=np.float64),
            }
            report = {}

            with tempfile.TemporaryDirectory() as tmp:
                base_fut = fut3[-1].copy()
                for tr in ("dlinear_revin", "itransformer_revin"):
                    adir = Path(tmp) / f"mono_{tr}"
                    res = wm._save_standalone_artifact(
                        tr,
                        "sequence_multivariate",
                        seq_arrays,
                        adir,
                        device="cpu",
                        config={
                            "lookback": 16,
                            "epochs": 10,
                            "future_channel_metadata": schema["future_channel_metadata"],
                            "action_policy": payload["spec"]["action_policy"],
                            "feature_schema": schema,
                        },
                        seed=23,
                        spec=payload["spec"],
                    )
                    assert res["action_policy_enforced"], res
                    manifest = {
                        "trainer": tr,
                        "kind": "sequence_multivariate",
                        "config": res["config"],
                        "spec": payload["spec"],
                        "feature_schema": schema,
                    }
                    wm._ARTIFACT_MODEL_LRU.clear()
                    p0_d, _ = wm._predict_from_artifact(
                        Path(res["weights_path"]),
                        manifest,
                        {"history": hist, "future": base_fut},
                        device="cpu",
                        spec=spec,
                        history_columns=cols,
                        future_columns=fcols,
                    )
                    p0 = np.asarray(p0_d["forecasts"], dtype=np.float64)
                    deltas = {}
                    for ci, cname in enumerate(fcols):
                        pf = base_fut.copy()
                        pf[:, ci] += 20.0
                        p1_d, _ = wm._predict_from_artifact(
                            Path(res["weights_path"]),
                            manifest,
                            {"history": hist, "future": pf},
                            device="cpu",
                            spec=spec,
                            history_columns=cols,
                            future_columns=fcols,
                        )
                        p1 = np.asarray(p1_d["forecasts"], dtype=np.float64)
                        d = p1 - p0
                        deltas[cname] = {"min": float(d.min()), "max": float(d.max())}
                    report[f"mono_{tr}"] = deltas

                    # control_blind=True directly on raw sequence -> EXACT 0.0 sensitivity to action cols!
                    cb_dir = Path(tmp) / f"cb_{tr}"
                    res_cb = wm._save_standalone_artifact(
                        tr,
                        "sequence_multivariate",
                        seq_arrays,
                        cb_dir,
                        device="cpu",
                        config={
                            "lookback": 16,
                            "epochs": 8,
                            "control_blind": True,
                            "future_channel_metadata": schema["future_channel_metadata"],
                        },
                        seed=23,
                        spec=payload["spec"],
                    )
                    cb_manifest = {
                        "trainer": tr,
                        "kind": "sequence_multivariate",
                        "config": res_cb["config"],
                        "spec": payload["spec"],
                    }
                    wm._ARTIFACT_MODEL_LRU.clear()
                    c0_d, _ = wm._predict_from_artifact(
                        Path(res_cb["weights_path"]),
                        cb_manifest,
                        {"history": seq_arrays["history_0"], "future": base_fut},
                        device="cpu",
                        spec=payload["spec"],
                        future_columns=fcols,
                    )
                    pf_act = base_fut.copy()
                    pf_act[:, 0] += 50.0  # dilution_event (role=action)
                    pf_act[:, 4] += 50.0  # neutral_ctrl (role=action)
                    c1_d, _ = wm._predict_from_artifact(
                        Path(res_cb["weights_path"]),
                        cb_manifest,
                        {"history": seq_arrays["history_0"], "future": pf_act},
                        device="cpu",
                        spec=payload["spec"],
                        future_columns=fcols,
                    )
                    c0 = np.asarray(c0_d["forecasts"], dtype=np.float64)
                    c1 = np.asarray(c1_d["forecasts"], dtype=np.float64)
                    report[f"cb_{tr}_max_abs"] = float(np.max(np.abs(c1 - c0)))

                # Tabular realmlp + tabm structural monotonicity & control_blind=True (SafeTensors reload)
                x_tab = np.column_stack([obs, dilution, phos, nd, temp, neut]).astype(np.float64)
                y_tab = np.column_stack([bio_a, bio_b]).astype(np.float64)
                for t_tr in ("realmlp", "tabm"):
                    tdir = Path(tmp) / f"mono_{t_tr}"
                    rt = wm._save_standalone_artifact(
                        t_tr,
                        "tabular",
                        {"X_train": x_tab, "y_train": y_tab},
                        tdir,
                        device="cpu",
                        config={
                            "epochs": 12,
                            "hidden_dim": 32,
                            "k_ensemble": 4,
                            "action_feature_indices": [1, 2, 3, 4, 5],
                            "action_monotonicity": [[-1, -1], [1, 1], [-1, -1], [-1, -1], [0, 0]],
                        },
                        seed=23,
                    )
                    t_manifest = {"trainer": t_tr, "kind": "tabular", "config": rt["config"]}
                    wm._ARTIFACT_MODEL_LRU.clear()
                    x0 = x_tab[-4:].copy()
                    tp0_d, _ = wm._predict_from_artifact(
                        Path(rt["weights_path"]), t_manifest, {"X": x0}, device="cpu"
                    )
                    tp0 = np.asarray(tp0_d["predictions"], dtype=np.float64)
                    tdeltas = {}
                    for ci, cname in ((1, "dilution"), (2, "phos"), (3, "nd"), (4, "temp"), (5, "neut")):
                        x1 = x0.copy()
                        x1[:, ci] += 20.0
                        tp1_d, _ = wm._predict_from_artifact(
                            Path(rt["weights_path"]), t_manifest, {"X": x1}, device="cpu"
                        )
                        tp1 = np.asarray(tp1_d["predictions"], dtype=np.float64)
                        d = tp1 - tp0
                        tdeltas[cname] = {"min": float(d.min()), "max": float(d.max())}
                    report[f"mono_{t_tr}"] = tdeltas

                    tcdir = Path(tmp) / f"cb_{t_tr}"
                    rtc = wm._save_standalone_artifact(
                        t_tr,
                        "tabular",
                        {"X_train": x_tab, "y_train": y_tab},
                        tcdir,
                        device="cpu",
                        config={
                            "epochs": 8,
                            "hidden_dim": 32,
                            "k_ensemble": 4,
                            "control_blind": True,
                            "action_feature_indices": [1, 5],
                        },
                        seed=23,
                    )
                    tc_manifest = {"trainer": t_tr, "kind": "tabular", "config": rtc["config"]}
                    wm._ARTIFACT_MODEL_LRU.clear()
                    cp0_d, _ = wm._predict_from_artifact(
                        Path(rtc["weights_path"]), tc_manifest, {"X": x0}, device="cpu"
                    )
                    x_pa = x0.copy()
                    x_pa[:, 1] += 80.0
                    x_pa[:, 5] -= 80.0
                    cp1_d, _ = wm._predict_from_artifact(
                        Path(rtc["weights_path"]), tc_manifest, {"X": x_pa}, device="cpu"
                    )
                    cp0 = np.asarray(cp0_d["predictions"], dtype=np.float64)
                    cp1 = np.asarray(cp1_d["predictions"], dtype=np.float64)
                    report[f"cb_{t_tr}_max_abs"] = float(np.max(np.abs(cp1 - cp0)))

            print(json.dumps(report))
            """
        )

        for tr in ("dlinear_revin", "itransformer_revin"):
            d = result[f"mono_{tr}"]
            self.assertLessEqual(d["dilution_event"]["max"], 1e-6, f"{tr} dilution: {d}")
            self.assertGreaterEqual(d["phosphorus_wc_pct"]["min"], -1e-6, f"{tr} phos: {d}")
            self.assertLessEqual(d["nd_filter_level"]["max"], 1e-6, f"{tr} nd: {d}")
            self.assertLessEqual(d["temperature_c"]["max"], 1e-6, f"{tr} temp: {d}")
            self.assertLessEqual(max(abs(d["neutral_ctrl"]["min"]), abs(d["neutral_ctrl"]["max"])), 1e-6)
            self.assertEqual(result[f"cb_{tr}_max_abs"], 0.0, f"{tr} control_blind leaked")

        for t_tr in ("realmlp", "tabm"):
            d = result[f"mono_{t_tr}"]
            self.assertLessEqual(d["dilution"]["max"], 1e-6, f"{t_tr} dilution: {d}")
            self.assertGreaterEqual(d["phos"]["min"], -1e-6, f"{t_tr} phos: {d}")
            self.assertLessEqual(d["nd"]["max"], 1e-6, f"{t_tr} nd: {d}")
            self.assertLessEqual(d["temp"]["max"], 1e-6, f"{t_tr} temp: {d}")
            self.assertEqual(max(abs(d["neut"]["min"]), abs(d["neut"]["max"])), 0.0, f"{t_tr} neut: {d}")
            self.assertEqual(result[f"cb_{t_tr}_max_abs"], 0.0, f"{t_tr} control_blind leaked")


class TestV33MultiScaleRegimePartitioning(unittest.TestCase):
    """Cluster 2.4: Canonical cadence/horizon regimes, per-regime partitioning & cross-cadence rejection."""

    def test_canonical_step_seconds_and_regime_key_equivalence(self) -> None:
        self.assertEqual(sf.parse_step_seconds("1h"), 3600)
        self.assertEqual(sf.parse_step_seconds("60m"), 3600)
        self.assertEqual(sf.parse_step_seconds("3600s"), 3600)
        self.assertEqual(sf.parse_step_seconds(3600), 3600)
        self.assertEqual(sf.parse_step_seconds("1d"), 86400)
        self.assertEqual(sf.parse_step_seconds("24h"), 86400)
        self.assertEqual(sf.parse_step_seconds("15min"), 900)
        self.assertEqual(wm.parse_step_seconds("1h"), 3600)
        self.assertEqual(wm.parse_step_seconds("60m"), 3600)

        self.assertEqual(
            sf.canonical_regime_key(step="1h", horizons=[24, 1, 6]),
            "3600s:1,6,24",
        )
        self.assertEqual(
            sf.canonical_regime_key(step="60m", horizons=[1, 6, 24]),
            "3600s:1,6,24",
        )
        self.assertEqual(
            wm.canonical_regime_key(step="24h", horizons=[1, 2, 3]),
            "86400s:1,2,3",
        )

    def test_cd1_heterogeneous_regime_partitioning_and_alias_serve_routing(self) -> None:
        items = _make_cd1_multiscale_items(seed=19)
        payload, used_ci, schema = sf.build_sequence_train_payload(items)
        self.assertTrue(used_ci)

        self.assertTrue(schema["heterogeneous_regimes"])
        self.assertEqual(schema["regime_keys"], ["3600s:1,6,24", "86400s:1,2,3"])
        self.assertEqual(len(schema["regime_summary"]), 2)
        parts = payload["spec"]["series_partitions"]
        self.assertGreaterEqual(len(parts), 2)
        part_by_rk = {p["regime_key"]: p for p in parts}
        self.assertEqual(part_by_rk["3600s:1,6,24"]["step_seconds"], 3600)
        self.assertEqual(part_by_rk["86400s:1,2,3"]["step_seconds"], 86400)

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "cd1_partitioned"
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_ci",
                _payload_to_seq_arrays(payload),
                art_dir,
                device="cpu",
                config={
                    "lookback": 16,
                    "feature_schema": schema,
                },
                seed=19,
                spec=payload["spec"],
            )
            saved_cfg = res["config"]
            self.assertEqual(len(saved_cfg["partitions"]), 2)
            self.assertEqual(int(res["metrics"]["n_partitions"]), 2)
            self.assertEqual(int(res["metrics"]["n_regimes"]), 2)
            self.assertTrue(saved_cfg["heterogeneous_regimes"])
            self.assertEqual(saved_cfg["regime_keys"], ["3600s:1,6,24", "86400s:1,2,3"])
            part_horizons = {p["regime_key"]: p["horizons"] for p in saved_cfg["partitions"]}
            self.assertEqual(part_horizons["3600s:1,6,24"], [1, 6, 24])
            self.assertEqual(part_horizons["86400s:1,2,3"], [1, 2, 3])

            manifest = {
                "trainer": "builtin_ridge_mlp",
                "kind": "sequence_ci",
                "config": saved_cfg,
                "spec": payload["spec"],
                "feature_schema": schema,
            }

            # Serve with equivalent cadence aliases ("60m" -> 3600s, "24h" -> 86400s)!
            wm._ARTIFACT_MODEL_LRU.clear()
            spec_h_alias = {**items[0]["spec"], "step": "60m"}
            pred_h, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history": items[0]["values"], "future": items[0]["fit_future"][-1]},
                device="cpu",
                spec=spec_h_alias,
                history_columns=items[0]["columns"],
                future_columns=items[0]["future_columns"],
            )
            arr_h = np.asarray(pred_h["forecasts"], dtype=np.float64)
            self.assertEqual(arr_h.shape, (2, 3))
            self.assertTrue(np.all(np.isfinite(arr_h)))

            spec_d_alias = {**items[1]["spec"], "step": "24h"}
            pred_d, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history": items[1]["values"], "future": items[1]["fit_future"][-1]},
                device="cpu",
                spec=spec_d_alias,
                history_columns=items[1]["columns"],
                future_columns=items[1]["future_columns"],
            )
            arr_d = np.asarray(pred_d["forecasts"], dtype=np.float64)
            self.assertEqual(arr_d.shape, (2, 3))
            self.assertTrue(np.all(np.isfinite(arr_d)))

    def test_cross_cadence_pooling_rejected_with_structured_diagnostic(self) -> None:
        items = _make_cd1_multiscale_items(seed=29)
        payload, _ci, _schema = sf.build_sequence_train_payload(items)
        histories = payload["histories"]
        futures = payload.get("futures")
        seq_spec = payload["spec"]

        # 1) Single-head _fit_sequence_estimator rejects heterogeneous series_partitions cleanly.
        with self.assertRaises(ValueError) as ctx:
            wm._fit_sequence_estimator(
                "builtin_ridge_mlp",
                histories[0],
                seq_spec,
                device="cpu",
                seed=29,
                config={"lookback": 16},
                extra_histories=histories[1:],
                future=futures[0] if futures else None,
                extra_futures=futures[1:] if futures else None,
            )
        msg = str(ctx.exception)
        self.assertIn("3600s:1,6,24", msg)
        self.assertIn("86400s:1,2,3", msg)

        # Explicit allow_cross_cadence_pooling=True opt-in still works when caller intentionally asks.
        ok_override = wm._fit_sequence_estimator(
            "builtin_ridge_mlp",
            histories[0],
            seq_spec,
            device="cpu",
            seed=29,
            config={
                "lookback": 16,
                "allow_cross_cadence_pooling": True,
            },
            extra_histories=histories[1:],
            future=futures[0] if futures else None,
            extra_futures=futures[1:] if futures else None,
        )
        self.assertEqual(ok_override["kind"], "builtin_seq")

        # 2) _save_standalone_artifact rejects cross_cadence_policy="reject" and misaligned series_partitions.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx_rej:
                wm._save_standalone_artifact(
                    "builtin_ridge_mlp",
                    "sequence_ci",
                    _payload_to_seq_arrays(payload),
                    Path(tmp) / "rej_policy",
                    device="cpu",
                    config={
                        "lookback": 16,
                        "cross_cadence_policy": "reject",
                    },
                    seed=29,
                    spec=seq_spec,
                )
            self.assertIn("3600s:1,6,24", str(ctx_rej.exception))
            self.assertIn("86400s:1,2,3", str(ctx_rej.exception))

            bad_spec = {
                **seq_spec,
                "series_partitions": [*seq_spec["series_partitions"], {"step": "15m", "horizons": [1, 4]}],
            }
            with self.assertRaises(ValueError) as ctx_mis:
                wm._save_standalone_artifact(
                    "builtin_ridge_mlp",
                    "sequence_ci",
                    _payload_to_seq_arrays(payload),
                    Path(tmp) / "rej_misaligned",
                    device="cpu",
                    config={"lookback": 16},
                    seed=29,
                    spec=bad_spec,
                )
            self.assertIn("refusing to pool", str(ctx_mis.exception).lower())

    def test_real_pytorch_cd1_per_regime_partitioning_end_to_end(self) -> None:
        result = _run_torch_snippet(
            """
            import json, tempfile
            from pathlib import Path
            import numpy as np
            import sequence_features as sf
            import worker_main as wm

            rng = np.random.default_rng(31)
            n_h = 160
            th = np.arange(n_h, dtype=np.float64)
            ext_t = 15.0 + 8.0 * np.sin(2.0 * np.pi * th / 24.0)
            heat = 20.0 + 2.0 * np.cos(2.0 * np.pi * th / 24.0)
            t_air = 18.0 + 0.35 * ext_t + 0.25 * heat + rng.normal(0, 0.1, n_h)
            rh = 70.0 - 0.8 * (t_air - 20.0) + rng.normal(0, 0.2, n_h)
            hist_h = np.column_stack([t_air, rh, ext_t, heat])
            fraw_h = np.column_stack([ext_t, heat])
            fut_h = np.zeros((n_h, 24, 2), dtype=np.float64)
            for i in range(n_h):
                for k in range(24):
                    fut_h[i, k, :] = fraw_h[min(n_h - 1, i + 1 + k), :]
            spec_h = {
                "task": "hourly_climate",
                "step": "1h",
                "targets": ["air_temp", "rel_humidity"],
                "horizons": [1, 6, 24],
                "season_steps": 24,
                "columns": [
                    {"name": "air_temp", "role": "target"},
                    {"name": "rel_humidity", "role": "target"},
                    {"name": "ext_temp", "role": "environment"},
                    {"name": "heat_setpoint", "role": "action"},
                ],
                "known_future_columns": ["ext_temp", "heat_setpoint"],
                "known_future_specs": [
                    {"name": "ext_temp", "role": "environment"},
                    {"name": "heat_setpoint", "role": "action"},
                ],
            }

            n_d = 96
            td = np.arange(n_d, dtype=np.float64)
            nut = 40.0 + 15.0 * np.sin(td * 0.3)
            dil = (rng.random(n_d) < 0.2).astype(np.float64)
            sp_a = 3.0 + 0.04 * nut - 0.5 * dil + rng.normal(0, 0.05, n_d)
            sp_b = 2.5 + 0.03 * nut - 0.4 * dil + rng.normal(0, 0.05, n_d)
            hist_d = np.column_stack([sp_a, sp_b, nut, dil])
            fraw_d = np.column_stack([nut, dil])
            fut_d = np.zeros((n_d, 3, 2), dtype=np.float64)
            for i in range(n_d):
                for k in range(3):
                    fut_d[i, k, :] = fraw_d[min(n_d - 1, i + 1 + k), :]
            spec_d = {
                "task": "daily_culture",
                "step": "1d",
                "targets": ["sp_a", "sp_b"],
                "horizons": [1, 2, 3],
                "season_steps": 1,
                "columns": [
                    {"name": "sp_a", "role": "target"},
                    {"name": "sp_b", "role": "target"},
                    {"name": "nutrients", "role": "environment"},
                    {"name": "dilute", "role": "action"},
                ],
                "known_future_columns": ["nutrients", "dilute"],
                "known_future_specs": [
                    {"name": "nutrients", "role": "environment"},
                    {"name": "dilute", "role": "action"},
                ],
            }

            items = [
                {
                    "task_id": "hourly_climate",
                    "values": hist_h,
                    "columns": ["air_temp", "rel_humidity", "ext_temp", "heat_setpoint"],
                    "fit_future": fut_h,
                    "future_columns": ["ext_temp", "heat_setpoint"],
                    "spec": spec_h,
                    "step": "1h",
                },
                {
                    "task_id": "daily_culture",
                    "values": hist_d,
                    "columns": ["sp_a", "sp_b", "nutrients", "dilute"],
                    "fit_future": fut_d,
                    "future_columns": ["nutrients", "dilute"],
                    "spec": spec_d,
                    "step": "1d",
                },
            ]
            payload, _ci, schema = sf.build_sequence_train_payload(items)
            arrays = {}
            for idx, h in enumerate(payload["histories"]):
                arrays[f"history_{idx}"] = np.asarray(h, dtype=np.float64)
                if payload.get("futures") is not None and payload["futures"][idx] is not None:
                    arrays[f"future_{idx}"] = np.asarray(payload["futures"][idx], dtype=np.float64)

            with tempfile.TemporaryDirectory() as tmp:
                adir = Path(tmp) / "cd1_torch"
                res = wm._save_standalone_artifact(
                    "dlinear_revin",
                    "sequence_ci",
                    arrays,
                    adir,
                    device="cpu",
                    config={
                        "lookback": 16,
                        "epochs": 8,
                        "feature_schema": schema,
                    },
                    seed=31,
                    spec=payload["spec"],
                )
                manifest = {
                    "trainer": "dlinear_revin",
                    "kind": "sequence_ci",
                    "config": res["config"],
                    "spec": payload["spec"],
                    "feature_schema": schema,
                }
                wm._ARTIFACT_MODEL_LRU.clear()
                ph_d, _ = wm._predict_from_artifact(
                    Path(res["weights_path"]),
                    manifest,
                    {"history": hist_h, "future": fut_h[-1]},
                    device="cpu",
                    spec={**spec_h, "step": "60m"},
                    history_columns=items[0]["columns"],
                    future_columns=items[0]["future_columns"],
                )
                pd_d, _ = wm._predict_from_artifact(
                    Path(res["weights_path"]),
                    manifest,
                    {"history": hist_d, "future": fut_d[-1]},
                    device="cpu",
                    spec={**spec_d, "step": "24h"},
                    history_columns=items[1]["columns"],
                    future_columns=items[1]["future_columns"],
                )
                ph = np.asarray(ph_d["forecasts"], dtype=np.float64)
                pd = np.asarray(pd_d["forecasts"], dtype=np.float64)
                print(json.dumps({
                    "n_partitions": int(res["metrics"]["n_partitions"]),
                    "n_regimes": int(res["metrics"]["n_regimes"]),
                    "regime_keys": res["config"]["regime_keys"],
                    "ph_shape": list(ph.shape),
                    "pd_shape": list(pd.shape),
                    "ph_finite": bool(np.all(np.isfinite(ph))),
                    "pd_finite": bool(np.all(np.isfinite(pd))),
                }))
            """
        )
        self.assertEqual(result["n_partitions"], 2)
        self.assertEqual(result["n_regimes"], 2)
        self.assertEqual(result["regime_keys"], ["3600s:1,6,24", "86400s:1,2,3"])
        self.assertEqual(result["ph_shape"], [2, 3])
        self.assertEqual(result["pd_shape"], [2, 3])
        self.assertTrue(result["ph_finite"])
        self.assertTrue(result["pd_finite"])


if __name__ == "__main__":
    unittest.main()
