"""V26 WS-5b regression & unit tests for Mode B model acquisition, sequence training, IPC, and security."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import config as config_mod
from ecogym.episodes.models import sequence_features as seq_feat
from ecogym.episodes.models import tabular_features as tab_feat
from ecogym.episodes.models import worker_main as worker_mod

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_WORKER_MAIN_PATH = _SRC_ROOT / "ecogym" / "episodes" / "models" / "worker_main.py"


def _find_torch_python() -> Path | None:
    """Locate a Python interpreter with real PyTorch installed (if available in this environment)."""

    candidates: list[Path] = []
    env_py = os.environ.get("ECOGYM_MODEL_PYTHON", "").strip()
    if env_py:
        p_env = Path(env_py).expanduser()
        if p_env.is_file():
            candidates.append(p_env)
    resolved_model_py = catalog_mod.resolve_model_python()
    if resolved_model_py is not None and resolved_model_py.is_file() and resolved_model_py not in candidates:
        candidates.append(resolved_model_py)
    cur_py = Path(sys.executable)
    if cur_py.is_file() and cur_py not in candidates:
        candidates.append(cur_py)
    for exe_name in ("python3",):
        found = shutil.which(exe_name)
        if found:
            p_found = Path(found).expanduser()
            if p_found.is_file() and p_found not in candidates:
                candidates.append(p_found)
    for py in candidates:
        try:
            probe = "import sys, numpy, torch; assert sys.version_info >= (3, 10) and hasattr(torch, 'nn')"
            proc = subprocess.run(
                [str(py), "-c", probe],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                return py
        except Exception:
            continue
    return None


def _load_installed_shim(ws_root: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(ws_root)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _worker_loader_preamble() -> str:
    return (
        "import importlib.util, sys\n"
        f"_wp = {str(_WORKER_MAIN_PATH)!r}\n"
        "_sp = importlib.util.spec_from_file_location('_v26_worker_main', _wp)\n"
        "wm = importlib.util.module_from_spec(_sp)\n"
        "sys.modules['_v26_worker_main'] = wm\n"
        "_sp.loader.exec_module(wm)\n"
    )


class V26ModeBModelsTests(unittest.TestCase):
    """Comprehensive tests for V26 WS-5b Mode B model tools fixes."""

    def test_01_autonomous_acquired_model_unlock_relocation_and_guardrails(self) -> None:
        # Compatibility lock: pretrained default stays strictly False.
        default_cfg = config_mod.ModelToolsConfig()
        self.assertFalse(default_cfg.model_pretrained_enabled)

        self.assertEqual(catalog_mod.catalog_ids_for_repo("amazon/chronos-2"), ("chronos2_cov", "chronos2_univar"))
        self.assertEqual(catalog_mod.catalog_ids_for_repo("google/timesfm-2.5-200m-pytorch"), ("timesfm25",))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir_1 = root / "acquired_v1"
            acq_dir_1.mkdir(parents=True)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir_1)}, clear=False):
                    cfg = config_mod.ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        model_acquire_enabled=True,
                    )
                    ctx = config_mod.ModelToolsContext.from_config(cfg, cache=cache, artifacts=arts, broker=broker)
                    assert ctx is not None
                    pre_allowed = ctx.allowed_models

                    # Strictly blocked before acquisition.
                    self.assertFalse(ctx.is_acquired_model("chronos2_cov"))
                    self.assertFalse(ctx.is_model_allowed("chronos2_cov"))
                    self.assertNotIn("chronos2_cov", pre_allowed)
                    avail_before = broker._list_available_payload(ctx, arts)
                    self.assertNotIn("chronos2_cov", avail_before["pretrained"])

                    manifest_doc = {
                        "schema": artifacts_mod.MODEL_TOOLS_MANIFEST_SCHEMA,
                        "pretrained": [{"alias": "c2", "model_id": "chronos2_cov"}],
                        "trainers": [],
                        "artifacts": [],
                    }
                    # Manifest validation rejects unacquired pretrained model.
                    probs_before = artifacts_mod.validate_model_tools_manifest(
                        manifest_doc,
                        allowed_models=pre_allowed,
                        store=arts,
                        model_context=ctx,
                    )
                    self.assertTrue(probs_before)

                    # Simulate autonomous mid-episode acquisition of amazon/chronos-2.
                    model_dir = acq_dir_1 / "amazon__chronos-2"
                    model_dir.mkdir(parents=True)
                    (model_dir / "config.json").write_text('{"model_type":"chronos2"}\n', encoding="utf-8")
                    reg = acquire_mod.AcquiredResourceRegistry(acq_dir_1)
                    rec = reg.record_model(
                        "amazon/chronos-2",
                        local_path=model_dir,
                        resolved_revision="rev123",
                        files_count=1,
                        size_bytes=26,
                    )
                    self.assertEqual(rec["rel_path"], "amazon__chronos-2")
                    self.assertIn("amazon/chronos-2", acquire_mod.acquired_repo_ids(acq_dir_1))

                    # Dynamically unlocked on the SAME live context (zero rebuild needed).
                    self.assertTrue(ctx.is_acquired_model("chronos2_cov"))
                    self.assertTrue(ctx.is_acquired_model("chronos2_univar"))
                    self.assertTrue(ctx.is_model_allowed("chronos2_cov"))
                    self.assertIn("chronos2_cov", ctx.allowed_models)
                    self.assertFalse(ctx.is_model_allowed("timesfm25"))  # unacquired remains blocked!

                    avail_after = broker._list_available_payload(ctx, arts)
                    self.assertIn("chronos2_cov", avail_after["pretrained"])
                    self.assertNotIn("timesfm25", avail_after["pretrained"])

                    # Cloned auto-derived context (runner.py:1016 pattern) ALSO unlocks dynamically.
                    cloned_ctx = config_mod.ModelToolsContext(config=cfg, allowed_models=pre_allowed)
                    self.assertTrue(cloned_ctx.is_model_allowed("chronos2_cov"))
                    self.assertIn("chronos2_cov", cloned_ctx.allowed_models)

                    # Manifest validation accepts acquired pretrained model.
                    probs_after = artifacts_mod.validate_model_tools_manifest(
                        manifest_doc,
                        allowed_models=pre_allowed,
                        store=arts,
                        model_context=ctx,
                    )
                    self.assertEqual(probs_after, [])

                    # Guardrail: acquire_enabled=False blocks acquired unlock.
                    cfg_no_acq = config_mod.ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_acquire_enabled=False,
                    )
                    ctx_no_acq = config_mod.ModelToolsContext.from_config(cfg_no_acq)
                    assert ctx_no_acq is not None
                    self.assertFalse(ctx_no_acq.is_model_allowed("chronos2_cov"))

                    # Guardrail: explicit restrictive enabled_models / allowed_models stays restrictive.
                    cfg_explicit = config_mod.ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_acquire_enabled=True,
                        enabled_models=("builtin_ridge_mlp",),
                    )
                    ctx_explicit = config_mod.ModelToolsContext.from_config(cfg_explicit)
                    assert ctx_explicit is not None
                    self.assertFalse(ctx_explicit.is_model_allowed("chronos2_cov"))

                    ctx_restricted = config_mod.ModelToolsContext(
                        config=cfg, allowed_models=("builtin_ridge_mlp",)
                    )
                    self.assertFalse(ctx_restricted.is_model_allowed("chronos2_cov"))

                # Relocate acquired_models_root while registry.json still stores OLD local_path!
                acq_dir_2 = root / "relocated_acquired_dir"
                shutil.move(str(acq_dir_1), str(acq_dir_2))
                self.assertFalse(acq_dir_1.exists())
                with mock.patch.dict(
                    os.environ,
                    {
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir_2),
                        shim_mod.JUDGE_RPC_ENV: "0",
                        broker_mod.BROKER_URL_ENV: "",
                        broker_mod.BROKER_TOKEN_ENV: "",
                    },
                    clear=False,
                ):
                    self.assertIn("amazon/chronos-2", acquire_mod.acquired_repo_ids(acq_dir_2))
                    shim_mod_inst = _load_installed_shim(root / "ws_reloc", "_test_v26_shim_reloc")
                    resolved = shim_mod_inst.acquired_model_path("amazon/chronos-2")
                    self.assertEqual(Path(resolved).resolve(), (acq_dir_2 / "amazon__chronos-2").resolve())
                    self.assertTrue(ctx.is_model_allowed("chronos2_cov"))
            finally:
                broker.close()

    def test_02_multiscale_sequence_training_no_target_std_poisoning_real_torch(self) -> None:
        torch_py = _find_torch_python()
        if torch_py is None:
            self.skipTest("real PyTorch interpreter not available")

        script = _worker_loader_preamble() + r"""
import json
import math
import numpy as np

rng = np.random.default_rng(123)
n_rows = 220
t = np.arange(n_rows, dtype=np.float64)
u_ctrl = np.sin(t / 7.0) + 0.5 * rng.normal(size=n_rows)
env_x = np.cos(t / 11.0)

# Series A: high scale (~800 +/- 40), positive control response (+25 * u_ctrl[i])
y_high = np.zeros(n_rows, dtype=np.float64)
y_high[0] = 800.0
for i in range(1, n_rows):
    y_high[i] = (
        800.0 + 0.65 * (y_high[i - 1] - 800.0) + 25.0 * u_ctrl[i]
        + 8.0 * env_x[i - 1] + rng.normal(0.0, 2.0)
    )

# Series B: low scale (~0.20 +/- 0.04), positive control response (+0.03 * u_ctrl[i])
y_low = np.zeros(n_rows, dtype=np.float64)
y_low[0] = 0.20
for i in range(1, n_rows):
    y_low[i] = (
        0.20 + 0.65 * (y_low[i - 1] - 0.20) + 0.03 * u_ctrl[i]
        + 0.01 * env_x[i - 1] + rng.normal(0.0, 0.002)
    )

split = 170
hist_hi_tr = np.column_stack([y_high[:split], env_x[:split]])
hist_lo_tr = np.column_stack([y_low[:split], env_x[:split]])
fut_tr = u_ctrl[:split, None]
spec = {
    "targets": ["y"],
    "horizons": [1],
    "season_steps": 1,
    "known_future_columns": ["u_ctrl"],
    "known_future_specs": [{"name": "u_ctrl", "role": "action"}],
}

# 1) Multi-series dlinear_revin with 4000x scale ratio (~800 vs ~0.20)
entry = wm._fit_sequence_estimator(
    "dlinear_revin",
    hist_hi_tr,
    spec,
    device="cpu",
    config={"lookback": 12, "epochs": 35, "lr": 2e-2, "refit_full": True},
    seed=7,
    extra_histories=[hist_lo_tr],
    future=fut_tr,
    extra_futures=[fut_tr],
    future_columns=["u_ctrl"],
)
assert entry["per_series_standardized"] is True
assert entry["metrics"]["refit_full"] == 1.0

# Evaluate both series on held-out tail vs persistence
errs_hi, pers_hi = [], []
errs_lo, pers_lo = [], []
for idx in range(split, n_rows - 1):
    h_hi = np.column_stack([y_high[idx - 16 : idx + 1], env_x[idx - 16 : idx + 1]])
    h_lo = np.column_stack([y_low[idx - 16 : idx + 1], env_x[idx - 16 : idx + 1]])
    f_step = np.array([[u_ctrl[idx + 1]]], dtype=np.float64)
    p_hi = float(wm._predict_sequence_entry(entry, h_hi, future=f_step, future_columns=["u_ctrl"])[0, 0])
    p_lo = float(wm._predict_sequence_entry(entry, h_lo, future=f_step, future_columns=["u_ctrl"])[0, 0])
    errs_hi.append((p_hi - y_high[idx + 1]) ** 2)
    pers_hi.append((y_high[idx] - y_high[idx + 1]) ** 2)
    errs_lo.append((p_lo - y_low[idx + 1]) ** 2)
    pers_lo.append((y_low[idx] - y_low[idx + 1]) ** 2)

rmse_hi = math.sqrt(float(np.mean(errs_hi)))
pers_rmse_hi = math.sqrt(float(np.mean(pers_hi)))
rmse_lo = math.sqrt(float(np.mean(errs_lo)))
pers_rmse_lo = math.sqrt(float(np.mean(pers_lo)))

# Counterfactual control probe on BOTH high-scale and low-scale targets
h_hi_probe = np.column_stack([y_high[split - 16 : split], env_x[split - 16 : split]])
h_lo_probe = np.column_stack([y_low[split - 16 : split], env_x[split - 16 : split]])
p_hi_0 = float(wm._predict_sequence_entry(entry, h_hi_probe, future=np.array([[0.0]]), future_columns=["u_ctrl"])[0, 0])
p_hi_1 = float(wm._predict_sequence_entry(entry, h_hi_probe, future=np.array([[2.0]]), future_columns=["u_ctrl"])[0, 0])
p_lo_0 = float(wm._predict_sequence_entry(entry, h_lo_probe, future=np.array([[0.0]]), future_columns=["u_ctrl"])[0, 0])
p_lo_1 = float(wm._predict_sequence_entry(entry, h_lo_probe, future=np.array([[2.0]]), future_columns=["u_ctrl"])[0, 0])

# Zero-history invariance check
zero_hist = np.zeros((16, 2), dtype=np.float64)
p_zero = float(wm._predict_sequence_entry(entry, zero_hist, future=np.array([[0.0]]), future_columns=["u_ctrl"])[0, 0])

# 2) Strict train-split normalizer fit: extreme outlier in final validation rows must NOT poison col_mean/col_std
hist_outlier = hist_hi_tr.copy()
hist_outlier[-5:, 0] = 1e6
ds_split = wm._prepare_torch_sequence_dataset(
    hist_outlier,
    1,
    [1],
    {"lookback": 12},
    val_split_for_norm=True,
)
assert float(ds_split["col_std"][0]) < 1000.0, f"val outlier leaked into col_std: {ds_split['col_std']}"

# 3) InvertedVarNet learnable exog_scale
it_entry = wm._fit_sequence_estimator(
    "itransformer_revin",
    hist_hi_tr,
    spec,
    device="cpu",
    config={"lookback": 12, "epochs": 2},
    seed=3,
    extra_histories=[hist_lo_tr],
    future=fut_tr,
    extra_futures=[fut_tr],
    future_columns=["u_ctrl"],
)
has_exog_scale = hasattr(it_entry["net"], "exog_scale") or hasattr(
    getattr(it_entry["net"], "base", None), "exog_scale"
)

print(json.dumps({
    "rmse_hi": rmse_hi,
    "pers_rmse_hi": pers_rmse_hi,
    "rmse_lo": rmse_lo,
    "pers_rmse_lo": pers_rmse_lo,
    "delta_hi": p_hi_1 - p_hi_0,
    "delta_lo": p_lo_1 - p_lo_0,
    "p_zero": p_zero,
    "has_exog_scale": has_exog_scale,
}))
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_SRC_ROOT)
        proc = subprocess.run(
            [str(torch_py), "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertLess(out["rmse_hi"], out["pers_rmse_hi"], f"high-scale target failed skill: {out}")
        self.assertLess(out["rmse_lo"], out["pers_rmse_lo"], f"low-scale target poisoned: {out}")
        self.assertGreater(out["delta_hi"], 1.0, f"high-scale control response collapsed: {out}")
        self.assertGreater(out["delta_lo"], 0.002, f"low-scale control response collapsed: {out}")
        self.assertTrue(np.isfinite(out["p_zero"]) and abs(out["p_zero"]) < 1e-4, f"zero-history broken: {out}")
        self.assertTrue(out["has_exog_scale"])

    def test_03_regime_partitioning_monotonicity_and_gbdt_failfast(self) -> None:
        # Structural regime partitioning separates (step, horizons, is_seasonal, has_segments).
        pk_seas = worker_mod._partition_key_for("1h", [1, 6], is_seasonal=True, has_segments=False)
        pk_non = worker_mod._partition_key_for("1h", [1, 6], is_seasonal=False, has_segments=False)
        pk_seg = worker_mod._partition_key_for("1h", [1, 6], is_seasonal=True, has_segments=True)
        self.assertNotEqual(pk_seas, pk_non)
        self.assertNotEqual(pk_seas, pk_seg)

        parts = [
            {"step": "1h", "trained_horizons": [1, 6], "is_seasonal": True, "has_segments": False, "tag": "seas"},
            {"step": "1h", "trained_horizons": [1, 6], "is_seasonal": False, "has_segments": False, "tag": "non"},
            {"step": "1h", "trained_horizons": [1, 6], "is_seasonal": True, "has_segments": True, "tag": "seg"},
        ]
        self.assertEqual(
            worker_mod._select_partition_entry(
                parts, {"step": "1h", "horizons": [1, 6], "season_steps": 1}, n_cols=3, has_segments=False
            )["tag"],
            "non",
        )
        self.assertEqual(
            worker_mod._select_partition_entry(
                parts, {"step": "1h", "horizons": [1, 6], "season_steps": 24}, n_cols=3, has_segments=True
            )["tag"],
            "seg",
        )

        # Causal action_monotonicity auto-estimation from calibration prefix.
        rng = np.random.default_rng(7)
        n = 150
        u_pos = rng.normal(size=n)
        u_neg = rng.normal(size=n)
        y = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            y[i] = 0.5 * y[i - 1] + 2.5 * u_pos[i] - 2.5 * u_neg[i] + rng.normal(0.0, 0.1)
        est = worker_mod.estimate_causal_action_monotonicity(
            [y[:, None]],
            futures=[np.column_stack([u_pos, u_neg])],
            n_targets=1,
            horizons=[1],
            action_indices=[0, 1],
        )
        self.assertEqual(est, [[1], [-1]])

        # BuiltinRidgeMLPModel strictly enforces +1 / -1 action_monotonicity even against inverted noise!
        x_tr = rng.normal(size=(120, 3))
        y_tr = -3.0 * x_tr[:, 0] + 3.0 * x_tr[:, 1] + 0.5 * x_tr[:, 2]
        model = worker_mod.BuiltinRidgeMLPModel(seed=0)
        model.fit(x_tr, y_tr, monotone_signs=[1, -1, 0])
        x_lo = np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.2]])
        x_hi_pos = np.array([[2.0, 0.0, 0.2], [5.0, 0.0, 0.2]])
        x_hi_neg = np.array([[0.0, 2.0, 0.2], [0.0, 5.0, 0.2]])
        p_base = model.predict(x_lo)
        p_pos = model.predict(x_hi_pos)
        p_neg = model.predict(x_hi_neg)
        self.assertGreaterEqual(float(p_pos[0] - p_base[0]), -1e-9)
        self.assertGreaterEqual(float(p_pos[1] - p_pos[0]), -1e-9)
        self.assertLessEqual(float(p_neg[0] - p_base[0]), 1e-9)
        self.assertLessEqual(float(p_neg[1] - p_neg[0]), 1e-9)

        # Real PyTorch TabMNet strictly enforces +1 / -1 action_monotonicity.
        torch_py = _find_torch_python()
        if torch_py is not None:
            tabm_script = _worker_loader_preamble() + r"""
import numpy as np

rng = np.random.default_rng(11)
x_tr = rng.normal(size=(120, 3))
y_tr = -2.5 * x_tr[:, 0] + 2.5 * x_tr[:, 1] + 0.3 * x_tr[:, 2]
ent = wm._fit_pytorch_tabm(
    x_tr, y_tr, device="cpu", config={"epochs": 12, "action_monotonicity": [1, -1, 0]}, seed=0
)
assert ent["metrics"].get("action_monotonicity_applied") == 1.0
p0 = wm._predict_tabular_entry(ent, np.array([[0.0, 0.0, 0.1]]))[0]
p_pos = wm._predict_tabular_entry(ent, np.array([[3.0, 0.0, 0.1]]))[0]
p_neg = wm._predict_tabular_entry(ent, np.array([[0.0, 3.0, 0.1]]))[0]
assert p_pos >= p0 - 1e-5, f"positive monotonicity violated: {p0} -> {p_pos}"
assert p_neg <= p0 + 1e-5, f"negative monotonicity violated: {p0} -> {p_neg}"
print("OK")
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = str(_SRC_ROOT)
            proc = subprocess.run(
                [str(torch_py), "-c", tabm_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

        # Multi-output GBDT standalone training fails fast BEFORE fitting k models.
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(worker_mod, "_fit_tabular_estimator", side_effect=AssertionError("must fail fast")),
                self.assertRaises(ValueError) as err,
            ):
                worker_mod._save_standalone_artifact(
                    "lightgbm",
                    "tabular_regressor",
                    {
                        "X_train": np.zeros((20, 3), dtype=np.float64),
                        "y_train": np.zeros((20, 2), dtype=np.float64),
                    },
                    Path(tmp),
                    device="cpu",
                    config={},
                    seed=0,
                )
            self.assertIn("2 outputs", str(err.exception))

    def test_04_feature_extraction_soundness_and_nullable_pandas(self) -> None:
        # 1) sequence_features backfills zero-std entries in per-task future stats from pooled stats.
        t_hist = np.column_stack([np.linspace(1.0, 20.0, 40), np.linspace(0.0, 1.0, 40)])
        t_fut_const = np.zeros((40, 2, 2), dtype=np.float64)
        t_fut_const[:, :, 1] = np.linspace(0.0, 10.0, 40)[:, None]
        t_fut_vary = np.zeros((40, 2, 2), dtype=np.float64)
        t_fut_vary[:, :, 0] = np.linspace(0.0, 4.0, 40)[:, None]
        t_fut_vary[:, :, 1] = np.linspace(0.0, 10.0, 40)[:, None]
        spec_sf = {
            "targets": ["y"],
            "horizons": [1, 2],
            "step": "1h",
            "season_steps": 1,
            "columns": [{"name": "y", "role": "target"}, {"name": "env_a", "role": "environment"}],
            "known_future_columns": ["u_const", "env_f"],
            "known_future_specs": [
                {"name": "u_const", "role": "action"},
                {"name": "env_f", "role": "environment"},
            ],
        }
        seq_items = [
            {
                "task_id": "t1",
                "values": t_hist,
                "fit_future": t_fut_const,
                "columns": ["y", "env_a"],
                "future_columns": ["u_const", "env_f"],
                "spec": spec_sf,
            },
            {
                "task_id": "t2",
                "values": t_hist,
                "fit_future": t_fut_vary,
                "columns": ["y", "env_a"],
                "future_columns": ["u_const", "env_f"],
                "spec": spec_sf,
            },
        ]
        _seq_payload, _ci, seq_schema = seq_feat.build_sequence_train_payload(seq_items)
        fstats = seq_schema["future_col_stats"]
        self.assertIn("u_const", fstats)
        self.assertGreater(float(fstats["u_const"][1]), 0.0)
        # Task t1 had zero-std u_const, and MUST be backfilled from pooled future stats!
        t1_fstats = seq_schema["future_col_stats_by_task"]["t1"]
        self.assertIn("u_const", t1_fstats)
        self.assertGreater(float(t1_fstats["u_const"][1]), 0.0)

        # 2) tabular_features preserves constant counterfactual step action & prevents horizon-H leakage into h=1.
        hist_const_act = np.column_stack([np.linspace(10.0, 20.0, 30), np.zeros(30, dtype=np.float64)])
        spec_tf = {
            "targets": ["y"],
            "horizons": [1, 4],
            "step": "1h",
            "season_steps": 1,
            "columns": [{"name": "y", "role": "target"}, {"name": "u_act", "role": "action"}],
            "known_future_columns": ["u_act"],
            "known_future_specs": [{"name": "u_act", "role": "action"}],
        }
        tab_items = [
            {
                "task_id": "t1",
                "values": hist_const_act,
                "fit_future": np.zeros((30, 4, 1)),
                "columns": ["y", "u_act"],
                "future_columns": ["u_act"],
                "spec": spec_tf,
            }
        ]
        # 3-tuple return arity lock on build_tabular_train_dataset!
        ds_tuple = tab_feat.build_tabular_train_dataset(tab_items)
        self.assertEqual(len(ds_tuple), 3)
        _x_tr, _y_tr, fschema = ds_tuple

        fut_step_a = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float64)
        fut_step_b = np.array([[1.0], [1.0], [1.0], [99.0]], dtype=np.float64)  # differs ONLY at h=4!
        fut_step_0 = np.array([[0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
        xa, _, _ = tab_feat.featurize_tabular_inference(
            hist_const_act,
            future=fut_step_a,
            spec=spec_tf,
            feature_schema=fschema,
            history_columns=["y", "u_act"],
            future_columns=["u_act"],
        )
        xb, _, _ = tab_feat.featurize_tabular_inference(
            hist_const_act,
            future=fut_step_b,
            spec=spec_tf,
            feature_schema=fschema,
            history_columns=["y", "u_act"],
            future_columns=["u_act"],
        )
        x0, _, _ = tab_feat.featurize_tabular_inference(
            hist_const_act,
            future=fut_step_0,
            spec=spec_tf,
            feature_schema=fschema,
            history_columns=["y", "u_act"],
            future_columns=["u_act"],
        )
        # h=1 row (row 0) must NOT change when only h=4 changes (zero horizon-H leakage)!
        np.testing.assert_allclose(xa[0], xb[0], atol=1e-12)
        # Constant step action 0 -> 1 must NOT be zeroed out!
        self.assertGreater(float(np.max(np.abs(xa[0] - x0[0]))), 0.1)

        # 3) Trailing-NaN origin_gap preserves seasonal anchor alignment without phase shift.
        season = 6
        series_clean = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0] * 3, dtype=np.float64)
        series_trail_nan = np.concatenate([series_clean, [np.nan]])
        # True origin n-1 (phase 0) -> h=1 targets phase 1 (val=20.0); with origin_gap=1, latest_idx=n-2.
        built_nan = tab_feat.channel_lag_features(
            series_trail_nan,
            len(series_clean) - 1,
            1,
            season_steps=season,
            max_horizon=2,
            use_seasonal_anchor=True,
            include_seasonal_slots=True,
            origin_gap=1,
        )
        assert built_nan is not None
        _feat_nan, anchor_nan, _ = built_nan
        self.assertAlmostEqual(anchor_nan, 20.0, places=6)

        # 4) Nullable pandas dtype handling via to_numpy(dtype=np.float64, na_value=np.nan).
        class _NullableFrameStub:
            def __init__(self, cols: list[str], arr: np.ndarray) -> None:
                self.columns = cols
                self._arr = arr
                self.seen_na_value = False

            def to_numpy(self, dtype: Any = None, **kwargs: Any) -> np.ndarray:
                if "na_value" not in kwargs:
                    raise TypeError("cannot convert pd.NA to float64 without na_value=np.nan")
                self.seen_na_value = True
                return np.asarray(self._arr, dtype=dtype)

        stub = _NullableFrameStub(["y", "u"], np.array([[1.0, np.nan], [2.0, 3.0]]))
        mat_t = tab_feat._df_to_float64(stub)
        self.assertTrue(stub.seen_na_value)
        self.assertTrue(np.isnan(mat_t[0, 1]))

        with tempfile.TemporaryDirectory() as tmp:
            shim_inst = _load_installed_shim(Path(tmp) / "ws_na", "_test_v26_shim_na")
            stub2 = _NullableFrameStub(["y", "u"], np.array([[1.0, np.nan], [2.0, 3.0]]))
            mat_s = shim_inst._df_to_float64(stub2)
            self.assertTrue(stub2.seen_na_value)
            self.assertTrue(np.isnan(mat_s[0, 1]))

    def test_05_segment_id_isolation_end_to_end(self) -> None:
        # 1) worker_main._slice_segment_history_tail isolates segment boundaries and >=2 trailing invalid rows.
        h = np.arange(10, dtype=np.float64)[:, None]
        seg_two = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        h_s = worker_mod._slice_segment_history_tail(h, 1, segment_id=seg_two)
        np.testing.assert_allclose(h_s[:, 0], [4.0, 5.0, 6.0, 7.0, 8.0, 9.0])

        # Single trailing -1 stays pinned to active segment (preserves generalization test semantics).
        seg_one_inv = np.array([1, 1, 1, 2, 2, -1], dtype=np.int64)
        h_s1 = worker_mod._slice_segment_history_tail(h[:6], 1, segment_id=seg_one_inv)
        np.testing.assert_allclose(h_s1[:, 0], [3.0, 4.0, 5.0])

        # >=2 trailing -1 barrier strictly isolates prior valid segment.
        seg_two_inv = np.array([1, 1, 1, 2, -1, -1], dtype=np.int64)
        h_s2 = worker_mod._slice_segment_history_tail(h[:6], 1, segment_id=seg_two_inv)
        np.testing.assert_allclose(h_s2[:, 0], [4.0, 5.0])

        # 2) Broker dense & sparse TSFM windows mask cross-segment rows to NaN!
        fit_vals = np.full((5, 2), 999.0, dtype=np.float64)
        fit_seg = np.full(5, 1, dtype=np.int64)
        stg_vals = np.vstack([np.full((3, 2), 100.0), np.full((3, 2), 200.0)])
        stg_seg = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
        dense_w = broker_mod._build_dense_causal_windows(
            fit_vals, stg_vals, context_length=8, fit_segment_id=fit_seg, stage_segment_id=stg_seg
        )
        # Position 3 is first row of segment 2: all earlier segment-1 rows MUST be NaN!
        self.assertTrue(np.all(np.isnan(dense_w[3, :-1, :])))
        np.testing.assert_allclose(dense_w[3, -1, :], [200.0, 200.0])
        # Position 5 (third row of seg 2): last 3 rows are 200.0, earlier 5 rows are NaN!
        self.assertTrue(np.all(np.isnan(dense_w[5, :-3, :])))
        np.testing.assert_allclose(dense_w[5, -3:, :], 200.0)

        sparse_w = broker_mod._build_sparse_causal_windows(
            fit_vals, stg_vals, [3, 5], context_length=8, fit_segment_id=fit_seg, stage_segment_id=stg_seg
        )
        np.testing.assert_allclose(sparse_w[0], dense_w[3], equal_nan=True)
        np.testing.assert_allclose(sparse_w[1], dense_w[5], equal_nan=True)

        # 3) handle_judge_call threads fit_segment_id / stage_segment_id into warmup_stage_tsfm!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                captured: list[dict[str, Any]] = []

                def _fake_worker(
                    op: str, _meta: Any, in_arrays: Any, **_kw: Any
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
                    captured.append({"op": op, "arrays": {k: v.copy() for k, v in in_arrays.items()}})
                    bw = in_arrays["batch_windows"]
                    return {"device_used": "cpu"}, {"forecasts": np.ones((bw.shape[0], 1, 1), dtype=np.float64)}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    resp = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos2_univar", "source": "raw_history", "context_length": 8},
                        session_id="s_seg",
                        ipc_dir=root / "ipc",
                        stage="val",
                        columns=["y", "u"],
                        fit_time=np.arange(5, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(5, 11, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1h",
                        spec={"targets": ["y"], "horizons": [1]},
                        position=3,
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                    )
                self.assertTrue(resp["ok"], resp)
                self.assertEqual(len(captured), 1)
                bw = captured[0]["arrays"]["batch_windows"]
                self.assertTrue(np.all(np.isnan(bw[3, :-1, :])))
            finally:
                broker.close()

    def test_06_fail_closed_control_blind_and_postprocess_track1_onnx_and_track2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                # 1) Track-1 ONNX: fail-closed control_blind masks undeclared future cols + physical postprocess!
                onnx_path = root / "dummy.onnx"
                onnx_path.write_bytes(b"FAKE_ONNX")
                seen_inputs: list[np.ndarray] = []

                class _FakeOrtSession:
                    def run(self, _out: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
                        seen_inputs.append(feeds["future"].copy())
                        # Emit (n_targets=2, n_horizons=1): out-of-bounds (-5.0) & non-zero for constant-zero target.
                        f_sum = float(np.sum(feeds["future"]))
                        return [np.array([[-5.0 + f_sum], [3.0 + f_sum]], dtype=np.float32)]

                manifest_onnx = {
                    "digest": "a" * 64,
                    "weights_sha256": "b" * 64,
                    "kind": "onnx_regressor",
                    "trainer": "custom_onnx",
                    "config": {"control_blind": True, "targets": ["y_a", "y_zero"]},
                    "feature_schema": {"control_blind": True},
                }
                loaded_onnx = {
                    "kind": "onnx",
                    "session": _FakeOrtSession(),
                    "inputs": [
                        ("history_tail", "tensor(float)", [12, 2]),
                        ("future", "tensor(float)", [1, 1]),
                    ],
                    "uses_torch": False,
                    "output_kind": "array",
                    "output_layout": "targets_first",
                    "manifest_kind": "onnx_regressor",
                    "trained_targets": ["y_a", "y_zero"],
                    "trained_horizons": [1],
                    "device_used": "cpu",
                }
                # History: y_a positive, y_zero strictly constant zero!
                hist_onnx = np.column_stack([np.full(12, 10.0), np.zeros(12)])
                spec_onnx = {
                    "targets": ["y_a", "y_zero"],
                    "horizons": [1],
                    "bounds": {"y_a": [0.0, 100.0], "y_zero": [0.0, 100.0]},
                    # Intentionally omit known_future_specs roles to verify FAIL-CLOSED masking!
                    "known_future_columns": ["mystery_ctrl"],
                }
                with mock.patch.object(worker_mod, "_load_artifact_model_cached", return_value=loaded_onnx):
                    out_a, _ = worker_mod._predict_from_artifact(
                        onnx_path,
                        manifest_onnx,
                        {"history_tail": hist_onnx, "future": np.array([[50.0]], dtype=np.float64)},
                        device="cpu",
                        spec=spec_onnx,
                        history_columns=["y_a", "y_zero"],
                        future_columns=["mystery_ctrl"],
                    )
                # Undeclared future column MUST have been masked to 0.0 (fail-closed)!
                self.assertAlmostEqual(float(seen_inputs[0][0, 0]), 0.0, places=6)
                # Physical postprocess MUST clip y_a (-5 -> 0.0) and preserve exact 0.0 on constant-zero y_zero!
                np.testing.assert_allclose(out_a["predictions"][:, 0], [0.0, 0.0], atol=1e-6)

                # 2) Track-2 sandbox_py: fail-closed control_blind on undeclared future + apply_physical_postprocess!
                model_def_src = """
import numpy as np
def predict(weights_path, arrays, manifest, spec):
    fut = arrays.get("future")
    f_val = float(np.nansum(fut)) if fut is not None else 0.0
    # Deliberately emit out-of-bounds (-10) for y_a and non-zero (4.0) for constant-zero y_zero
    return {"y_a": [-10.0 + f_val], "y_zero": [4.0 + f_val]}
"""
                w_buf = io.BytesIO()
                np.savez(w_buf, w=np.array([1.0], dtype=np.float64))
                art_sb = arts.save(
                    name="track2_cb_post",
                    kind="custom_model",
                    trainer="custom_model",
                    weights=w_buf.getvalue(),
                    weights_filename="weights.npz",
                    model_def=model_def_src,
                    config={"control_blind": True},
                    feature_schema={"control_blind": True},
                    train_tasks=["t1"],
                    max_stage="val",
                )
                fc_sb_0, _ = broker.predict_artifact(
                    art_sb["digest"],
                    {"history_tail": hist_onnx, "future": np.array([[0.0]], dtype=np.float64)},
                    spec=spec_onnx,
                    columns=["y_a", "y_zero"],
                    future_columns=["mystery_ctrl"],
                )
                fc_sb_99, _ = broker.predict_artifact(
                    art_sb["digest"],
                    {"history_tail": hist_onnx, "future": np.array([[99.0]], dtype=np.float64)},
                    spec=spec_onnx,
                    columns=["y_a", "y_zero"],
                    future_columns=["mystery_ctrl"],
                )
                # Fail-closed control_blind: future=99 MUST produce identical output to future=0!
                self.assertEqual(fc_sb_0, fc_sb_99)
                # Physical postprocess: y_a clipped from -10 -> 0.0; constant-zero y_zero forced to 0.0!
                self.assertAlmostEqual(fc_sb_0["y_a"][0], 0.0, places=6)
                self.assertAlmostEqual(fc_sb_0["y_zero"][0], 0.0, places=6)
            finally:
                broker.close()

    def test_07_stage_batched_artifact_warmup_o1_ipc_and_64kb_inline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                rng = np.random.default_rng(42)
                n_fit, n_stage = 50, 15
                t_all = np.arange(n_fit + n_stage, dtype=np.float64)
                u_all = np.sin(t_all / 5.0)
                y_all = np.zeros(t_all.size, dtype=np.float64)
                y_all[0] = 10.0
                for idx_y in range(1, t_all.size):
                    y_all[idx_y] = (
                        10.0
                        + 0.4 * (y_all[idx_y - 1] - 10.0)
                        + 2.5 * u_all[idx_y]
                        + rng.normal(0.0, 0.05)
                    )
                all_vals = np.column_stack([y_all, u_all])
                fit_vals = all_vals[:n_fit]
                stg_vals = all_vals[n_fit:]
                fit_fut = np.stack(
                    [
                        np.roll(u_all, -1)[:n_fit, None],
                        np.roll(u_all, -2)[:n_fit, None],
                    ],
                    axis=1,
                )
                stg_fut_3d = np.stack(
                    [
                        np.roll(u_all, -1)[n_fit:, None],
                        np.roll(u_all, -2)[n_fit:, None],
                    ],
                    axis=1,
                )  # (N_stage, H=2, 1)
                spec = {
                    "targets": ["y"],
                    "horizons": [1, 2],
                    "step": "1h",
                    "season_steps": 1,
                    "columns": [{"name": "y", "role": "target"}, {"name": "u_act", "role": "action"}],
                    "known_future_columns": ["u_act"],
                    "known_future_specs": [{"name": "u_act", "role": "action"}],
                }
                x_tr, y_tr, fschema = tab_feat.build_tabular_train_dataset(
                    [
                        {
                            "task_id": "t1",
                            "values": fit_vals,
                            "fit_future": fit_fut,
                            "columns": ["y", "u_act"],
                            "future_columns": ["u_act"],
                            "spec": spec,
                        }
                    ]
                )
                art = broker.train_standalone(
                    name="stage_batch_tab",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=fschema,
                    train_tasks=["t1"],
                    seed=0,
                )

                # Verify compatibility lock: broker.predict_artifact returns exact 2-tuple (out, hit).
                direct_res = broker.predict_artifact(
                    art["digest"],
                    {"history_tail": np.vstack([fit_vals, stg_vals[:1]]), "future": stg_fut_3d[0]},
                    spec=spec,
                    columns=["y", "u_act"],
                    future_columns=["u_act"],
                )
                self.assertIsInstance(direct_res, tuple)
                self.assertEqual(len(direct_res), 2)
                direct_fc_0, _ = direct_res

                # Clear single-origin LRU so we measure ONLY stage-batched IPC calls!
                with broker._artifact_pred_lock:
                    broker._artifact_pred_lru.clear()

                worker_calls: list[str] = []
                orig_call = broker._worker_call_with_arrays

                def _counting_call(op: str, *args: Any, **kwargs: Any) -> Any:
                    worker_calls.append(op)
                    return orig_call(op, *args, **kwargs)

                ipc_dir = root / "judge_ipc"
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_counting_call):
                    stage_fcs: list[dict[str, list[float]]] = []
                    for pos in range(n_stage):
                        hist_tail = np.vstack([fit_vals, stg_vals[: pos + 1]])
                        resp = broker.handle_judge_call(
                            "predict_artifact",
                            {
                                "digest": art["digest"],
                                "spec": spec,
                                "history_columns": ["y", "u_act"],
                                "future_columns": ["u_act"],
                                "arrays_inline": {
                                    "history_tail": {
                                        "data": hist_tail.tolist(),
                                        "shape": list(hist_tail.shape),
                                        "dtype": "float64",
                                    },
                                    "future": {
                                        "data": stg_fut_3d[pos].tolist(),
                                        "shape": list(stg_fut_3d[pos].shape),
                                        "dtype": "float64",
                                    },
                                },
                            },
                            session_id="s_batch",
                            ipc_dir=ipc_dir,
                            stage="val",
                            columns=["y", "u_act"],
                            fit_time=np.arange(n_fit, dtype=np.int64),
                            fit_values=fit_vals,
                            stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=stg_fut_3d,
                            future_columns=["u_act"],
                        )
                        self.assertTrue(resp["ok"], resp)
                        stage_fcs.append(resp["result"]["forecasts"])

                    # 15 streaming origins MUST execute in exactly 1 batched worker RPC!
                    self.assertEqual(worker_calls, ["predict_artifact_batch"])
                    np.testing.assert_allclose(stage_fcs[0]["y"], direct_fc_0["y"], atol=1e-9)

                    # Counterfactual perturbed future at pos=5 MUST bypass stage cache and hit single-origin path!
                    pert_fut = stg_fut_3d[5] + 5.0
                    hist_5 = np.vstack([fit_vals, stg_vals[:6]])
                    resp_cf = broker.handle_judge_call(
                        "predict_artifact",
                        {
                            "digest": art["digest"],
                            "spec": spec,
                            "history_columns": ["y", "u_act"],
                            "future_columns": ["u_act"],
                            "arrays_inline": {
                                "history_tail": {
                                    "data": hist_5.tolist(),
                                    "shape": list(hist_5.shape),
                                    "dtype": "float64",
                                },
                                "future": {
                                    "data": pert_fut.tolist(),
                                    "shape": list(pert_fut.shape),
                                    "dtype": "float64",
                                },
                            },
                        },
                        session_id="s_batch",
                        ipc_dir=ipc_dir,
                        stage="val",
                        columns=["y", "u_act"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1h",
                        spec=spec,
                        position=5,
                        stage_future=stg_fut_3d,
                        future_columns=["u_act"],
                    )
                    self.assertTrue(resp_cf["ok"], resp_cf)
                    self.assertEqual(worker_calls[-1], "predict_artifact")
                    self.assertGreater(abs(resp_cf["result"]["forecasts"]["y"][0] - stage_fcs[5]["y"][0]), 1e-4)

                # Verify predict_artifact_batch end-to-end via broker + client_shim HTTP.
                ctx = config_mod.ModelToolsContext.from_config(
                    config_mod.ModelToolsConfig(model_tools_enabled=True),
                    cache=cache,
                    artifacts=arts,
                    broker=broker,
                )
                sess = broker.register_http_session(context=ctx)
                shim_inst = _load_installed_shim(root / "ws_batch", "_test_v26_shim_batch")
                with mock.patch.dict(
                    os.environ,
                    {
                        broker_mod.BROKER_URL_ENV: sess["url"],
                        broker_mod.BROKER_TOKEN_ENV: sess["token"],
                        shim_mod.JUDGE_RPC_ENV: "0",
                    },
                    clear=False,
                ):
                    batch_out = shim_inst.predict_artifact_batch(
                        art["digest"],
                        [
                            {"payload": np.vstack([fit_vals, stg_vals[:1]]), "future": stg_fut_3d[0]},
                            {"payload": np.vstack([fit_vals, stg_vals[:4]]), "future": stg_fut_3d[3]},
                        ],
                        history_columns=["y", "u_act"],
                        future_columns=["u_act"],
                        spec=spec,
                    )
                self.assertEqual(len(batch_out), 2)
                np.testing.assert_allclose(batch_out[0]["y"], stage_fcs[0]["y"], atol=1e-9)
                np.testing.assert_allclose(batch_out[1]["y"], stage_fcs[3]["y"], atol=1e-9)

                # Verify 64 KB inline RPC cap for predict_artifact (20 KB array inlined without .npz file!).
                recorded_wire: list[dict[str, Any]] = []

                class _FakeRpc:
                    def call(self, method: str, wire_payload: dict[str, Any]) -> dict[str, Any]:
                        recorded_wire.append({"method": method, "wire": dict(wire_payload)})
                        return {"ok": True, "result": {"output_kind": "forecasts", "forecasts": {"y": [1.0]}}}

                arr_20kb = np.ones((1250, 2), dtype=np.float64)  # 20,000 bytes (< 64 KB)
                rpc_env = {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)}
                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeRpc()}),
                    mock.patch.dict(os.environ, rpc_env),
                ):
                    shim_inst.predict_artifact(art["digest"], arr_20kb, spec=spec)
                self.assertEqual(len(recorded_wire), 1)
                self.assertIn("arrays_inline", recorded_wire[0]["wire"])
                self.assertNotIn("ipc_file", recorded_wire[0]["wire"])
            finally:
                broker.close()

    def test_08_cache_soundness_concurrency_req_id_and_tirex2_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = cache_mod.ModelCache(root / "cache")
            arts = artifacts_mod.ArtifactStore(root / "arts")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                # 1) ModelCache rejects symlinked .npz/.meta.json.
                k_sym = cache.make_key("infer", {"tag": "sym"}, None)
                npz_p = cache.put("infer", k_sym, {"a": np.array([1.0])}, meta={"ok": True})
                real_copy = root / "outside.npz"
                shutil.move(str(npz_p), str(real_copy))
                npz_p.symlink_to(real_copy)
                self.assertIsNone(cache.get("infer", k_sym))

                # 2) TSFM cache key includes season_steps, min_coverage, and column/future roles.
                fit_t = np.arange(10, dtype=np.int64)
                stg_t = np.arange(10, 14, dtype=np.int64)
                fit_v = np.ones((10, 2), dtype=np.float64)
                stg_v = np.ones((4, 2), dtype=np.float64)
                spec_1 = {
                    "targets": ["y"],
                    "horizons": [1],
                    "season_steps": 1,
                    "min_coverage": 0.2,
                    "columns": [{"name": "y", "role": "target"}, {"name": "x", "role": "environment"}],
                }
                spec_2 = {**spec_1, "season_steps": 24}
                spec_3 = {**spec_1, "min_coverage": 0.5}
                spec_4 = {**spec_1, "columns": [{"name": "y", "role": "target"}, {"name": "x", "role": "action"}]}
                keys = []
                for sp in (spec_1, spec_2, spec_3, spec_4):
                    *_, dk = broker._prepare_tsfm_warmup_inputs(
                        "chronos2_univar",
                        stage="val",
                        columns=["y", "x"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=sp,
                        stage_future=None,
                        future_columns=(),
                        future_to_past_col_map=None,
                        context_length=8,
                        params={},
                        eff_device="cpu",
                        eff_cache=cache,
                    )
                    keys.append(dk)
                self.assertEqual(len(set(keys)), 4)

                # 3) warmup_probe_tsfm circuit breaker opens on failure & blocks duplicate worker calls.
                probe_calls = {"n": 0}

                def _fail_probe(*_a: Any, **_k: Any) -> Any:
                    probe_calls["n"] += 1
                    raise RuntimeError("boom_probe")

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fail_probe):
                    with self.assertRaises(RuntimeError):
                        broker.warmup_probe_tsfm(
                            "chronos2_univar",
                            stage="val",
                            columns=["y", "x"],
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=stg_t,
                            stage_values=stg_v,
                            step="1h",
                            spec=spec_1,
                            probe_positions=[0, 1],
                            context_length=8,
                        )
                    with self.assertRaises(broker_mod.WarmupCircuitBreakerOpen):
                        broker.warmup_probe_tsfm(
                            "chronos2_univar",
                            stage="val",
                            columns=["y", "x"],
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=stg_t,
                            stage_values=stg_v,
                            step="1h",
                            spec=spec_1,
                            probe_positions=[0, 1],
                            context_length=8,
                        )
                self.assertEqual(probe_calls["n"], 1)

                # 4) Same-gen standalone train dedup + code version / device cache key soundness.
                rng = np.random.default_rng(5)
                x_tr = rng.normal(size=(40, 3))
                y_tr = x_tr[:, 0] + 0.2
                a1 = broker.train_standalone(
                    name="dedup_m",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    train_tasks=["t1"],
                    created_by_run="run_x",
                    created_by_gen=3,
                    seed=0,
                )
                self.assertEqual(broker._gen_train_dedup_hits, 0)
                a2 = broker.train_standalone(
                    name="dedup_m",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    train_tasks=["t1"],
                    created_by_run="run_x",
                    created_by_gen=3,
                    seed=0,
                )
                self.assertEqual(a1["digest"], a2["digest"])
                self.assertEqual(broker._gen_train_dedup_hits, 1)

                # 5) _handle_pred_lru isolates custom models with different weights_sha256.
                script_rand = """
import os, numpy as np
def fit(history, spec, future=None, config=None):
    # Different random weight on each call!
    w = np.array([float(int.from_bytes(os.urandom(2), 'little')) + 1.0], dtype=np.float64)
    return {"w": w}
def predict(weights, history, spec, future=None):
    return {"y": [float(weights["w"][0])]}
"""
                h_hist = np.ones((10, 1), dtype=np.float64)
                sp_c = {"targets": ["y"], "horizons": [1]}
                ch1, _ = broker.fit_custom_model(script_rand, h_hist, sp_c, session_id="cs1", device="cpu")
                ch2, _ = broker.fit_custom_model(script_rand, h_hist, sp_c, session_id="cs1", device="cpu")
                p_c1, hit_c1 = broker.predict_custom_model(ch1, h_hist, sp_c, session_id="cs1")
                p_c2, hit_c2 = broker.predict_custom_model(ch2, h_hist, sp_c, session_id="cs1")
                self.assertFalse(hit_c1)
                self.assertFalse(hit_c2)
                self.assertNotEqual(p_c1["y"][0], p_c2["y"][0])

                # 6) artifacts.update_metrics thread safety under concurrent writers.
                errs_lock: list[Exception] = []

                def _upd(i: int) -> None:
                    try:
                        arts.update_metrics(a1["digest"], {f"m_{i}": float(i)})
                    except Exception as exc:
                        errs_lock.append(exc)

                threads = [threading.Thread(target=_upd, args=(i,)) for i in range(12)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)
                self.assertEqual(errs_lock, [])
                merged = arts.verify(a1["digest"])["manifest"]["metrics"]
                for i in range(12):
                    self.assertIn(f"m_{i}", merged)

                # 7) _ResidentWorker.call rejects req_id != resp_id and kills worker!
                w = broker_mod._ResidentWorker(Path(sys.executable), "cpu", root / "ipc_desync")
                fake_proc = mock.MagicMock()
                fake_proc.poll.return_value = None
                fake_proc.stdin = io.BytesIO()
                fake_proc.stdout = io.BytesIO(json.dumps({"id": "wrong_id", "ok": True, "result": {}}).encode() + b"\n")
                fake_proc.stderr = None
                w._proc = fake_proc
                with self.assertRaises(RuntimeError) as err_desync:
                    w.call({"op": "ping"}, timeout=5.0)
                self.assertIn("protocol desync", str(err_desync.exception))
                self.assertIsNone(w._proc)

                # 8) _load_tirex2 reports truthful device_used='cpu' on CUDA fallback & preserves 2-tuple return!
                class _FakeTirexModel:
                    def to(self, _d: Any) -> Any:
                        return self

                class _FakeLoadModel:
                    def __call__(self, _path: str, device: str = "cpu") -> Any:
                        if device != "cpu":
                            raise RuntimeError("CUDA driver mismatch")
                        return _FakeTirexModel()

                fake_tirex_pkg = mock.MagicMock()
                fake_tirex_pkg.load_model = _FakeLoadModel()
                fake_tirex_pkg.TimeseriesType = object()
                worker_mod._MODEL_CACHE.clear()
                worker_mod._MODEL_DEVICE_USED.clear()
                worker_mod._MODEL_HF_FALLBACK_INFO.clear()
                try:
                    with (
                        mock.patch.dict(sys.modules, {"tirex2": fake_tirex_pkg}),
                        mock.patch.object(worker_mod, "_resolve_acquired_hf_source", return_value="NX-AI/TiRex-2"),
                    ):
                        loaded_t = worker_mod._load_tirex2("cuda")
                        self.assertIsInstance(loaded_t, tuple)
                        self.assertEqual(len(loaded_t), 2)
                        self.assertEqual(worker_mod._MODEL_DEVICE_USED.get("tirex2::cuda"), "cpu")
                        self.assertIn("tirex2::cpu", worker_mod._MODEL_CACHE)
                finally:
                    worker_mod._MODEL_CACHE.clear()
                    worker_mod._MODEL_DEVICE_USED.clear()
                    worker_mod._MODEL_HF_FALLBACK_INFO.clear()

                # 9) _ARTIFACT_MODEL_LRU includes manifest digest so updated manifest doesn't collide!
                w_npz = root / "art_lru.npz"
                rm = worker_mod.BuiltinRidgeMLPModel(seed=0)
                rm.fit(np.arange(20, dtype=np.float64).reshape(10, 2), np.arange(10, dtype=np.float64))
                np.savez(w_npz, **rm.tensors)
                base_m = {
                    "weights_sha256": "a" * 64,
                    "kind": "tabular_regressor",
                    "trainer": "builtin_ridge_mlp",
                    "config": {},
                }
                m_a = {"digest": "1" * 64, **base_m}
                m_b = {"digest": "2" * 64, **base_m}
                worker_mod._ARTIFACT_MODEL_LRU.clear()
                worker_mod._load_artifact_model_cached(w_npz, m_a, "cpu")
                worker_mod._load_artifact_model_cached(w_npz, m_b, "cpu")
                self.assertEqual(len(worker_mod._ARTIFACT_MODEL_LRU), 2)
                worker_mod._ARTIFACT_MODEL_LRU.clear()
            finally:
                broker.close()

    def test_09_portable_security_boundaries_ipc_secrets_and_http_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc_sec"
            ipc_dir.mkdir(parents=True)

            # 1) FIFO rejection without hanging (O_NONBLOCK + S_ISREG).
            if hasattr(os, "mkfifo"):
                fifo_path = ipc_dir / "evil_fifo.npz"
                os.mkfifo(fifo_path)
                with self.assertRaises(PermissionError):
                    broker_mod._load_untrusted_ipc_npz(fifo_path)

            # 2) Symlink rejection (both _safe_ipc_file and _load_untrusted_ipc_npz).
            real_npz = root / "secret.npz"
            np.savez(real_npz, x=np.array([1.0]))
            sym_npz = ipc_dir / "link.npz"
            sym_npz.symlink_to(real_npz)
            with self.assertRaises(PermissionError):
                broker_mod._safe_ipc_file(ipc_dir, "link.npz")
            with self.assertRaises(PermissionError):
                broker_mod._load_untrusted_ipc_npz(sym_npz)

            # 3) Oversized IPC file rejection.
            big_npz = ipc_dir / "big.npz"
            big_npz.write_bytes(b"0" * 2048)
            with self.assertRaises(ValueError):
                broker_mod._load_untrusted_ipc_npz(big_npz, max_bytes=1024)

            # 4) Zip-bomb uncompressed-size guard on .npz!
            zb_buf = io.BytesIO()
            with zipfile.ZipFile(zb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("huge.npy", b"\x00" * (2 * 1024 * 1024))
            zb_path = ipc_dir / "bomb.npz"
            zb_path.write_bytes(zb_buf.getvalue())
            with (
                mock.patch.object(broker_mod, "MAX_IPC_UNCOMPRESSED_BYTES", 512 * 1024),
                self.assertRaises(ValueError) as err_zb,
            ):
                broker_mod._load_untrusted_ipc_npz(zb_path)
            self.assertIn("uncompressed", str(err_zb.exception).lower())

            # 5) Secret stripping in sanitize_subprocess_env & live _ResidentWorker env!
            dirty_env = {
                "PATH": "/usr/bin",
                "OPENAI_API_KEY": "sk-secret",
                "ANTHROPIC_API_KEY": "sk-ant-secret",
                "AWS_SECRET_ACCESS_KEY": "aws-secret",
                "ECOGYM_MODEL_BROKER_API_TOKEN": "tok-secret",
                "HF_TOKEN": "hf_secret",
                "TOKENIZERS_PARALLELISM": "false",
            }
            clean_no_hf = acquire_mod.sanitize_subprocess_env(dirty_env, allow_hf_token=False)
            self.assertEqual(clean_no_hf["PATH"], "/usr/bin")
            self.assertEqual(clean_no_hf["TOKENIZERS_PARALLELISM"], "false")
            stripped_keys = (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "AWS_SECRET_ACCESS_KEY",
                "ECOGYM_MODEL_BROKER_API_TOKEN",
                "HF_TOKEN",
            )
            for k in stripped_keys:
                self.assertNotIn(k, clean_no_hf)

            clean_with_hf = acquire_mod.sanitize_subprocess_env(dirty_env, allow_hf_token=True)
            self.assertEqual(clean_with_hf["HF_TOKEN"], "hf_secret")
            self.assertNotIn("OPENAI_API_KEY", clean_with_hf)

            # Verify _ResidentWorker strips secrets when launching subprocess!
            captured_env: dict[str, str] = {}

            def _fake_popen(_argv: Any, **kwargs: Any) -> Any:
                captured_env.update(kwargs.get("env") or {})
                proc = mock.MagicMock()
                proc.poll.return_value = None
                proc.stdin = io.BytesIO()
                proc.stdout = io.BytesIO(json.dumps({"op": "ready", "device": "cpu"}).encode() + b"\n")
                proc.stderr = None
                return proc

            w_sec = broker_mod._ResidentWorker(Path(sys.executable), "cpu", root / "ipc_wsec")
            with (
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-live", "HF_TOKEN": "hf-live"}, clear=False),
                mock.patch.object(subprocess, "Popen", side_effect=_fake_popen),
            ):
                w_sec._start_locked(timeout=5.0)
            self.assertNotIn("OPENAI_API_KEY", captured_env)
            self.assertNotIn("HF_TOKEN", captured_env)

            # 6) HTTP fit_custom_model timeout capping, train_budget_remaining enforcement, & refund on failure.
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                cfg = config_mod.ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_train_seconds=12.0,
                    model_max_trains_per_gen=1,
                )
                ctx = config_mod.ModelToolsContext.from_config(
                    cfg, cache=broker.cache, artifacts=broker.artifacts, broker=broker
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx)
                url, token = sess["url"], sess["token"]

                seen_timeouts: list[float] = []

                def _fake_fit_custom(*_a: Any, **kwargs: Any) -> tuple[str, bool]:
                    seen_timeouts.append(float(kwargs["timeout"]))
                    if kwargs.get("config", {}).get("fail"):
                        raise RuntimeError("forced custom fit failure")
                    return "cust_ok_1", False

                hist_b64 = broker_mod._encode_npz_b64({"history": np.ones((10, 1), dtype=np.float64)})

                def _post_rpc(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    req = urllib.request.Request(
                        f"{url}/v1/rpc",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        return exc.code, json.loads(exc.read().decode("utf-8"))

                with mock.patch.object(broker, "fit_custom_model", side_effect=_fake_fit_custom):
                    # Failed attempt refunds train budget!
                    st_fail, _ = _post_rpc({
                        "method": "fit_custom_model",
                        "payload": {"script_source": "x=1", "timeout": 99999.0, "config": {"fail": True}},
                        "arrays_npz_b64": hist_b64,
                    })
                    self.assertEqual(st_fail, 500)
                    self.assertEqual(ctx.train_budget_remaining, 1)
                    # Timeout MUST be capped to model_train_seconds (12.0), NOT 99999.0!
                    self.assertLessEqual(seen_timeouts[-1], 12.0)

                    # Successful attempt consumes train budget (1 -> 0).
                    st_ok, body_ok = _post_rpc({
                        "method": "fit_custom_model",
                        "payload": {"script_source": "x=1", "timeout": 99999.0, "config": {}},
                        "arrays_npz_b64": hist_b64,
                    })
                    self.assertEqual(st_ok, 200, body_ok)
                    self.assertEqual(ctx.train_budget_remaining, 0)

                    # Next attempt MUST be rejected with HTTP 403 (budget exhausted)!
                    st_exhaust, body_ex = _post_rpc({
                        "method": "fit_custom_model",
                        "payload": {"script_source": "x=1", "timeout": 5.0, "config": {}},
                        "arrays_npz_b64": hist_b64,
                    })
                    self.assertEqual(st_exhaust, 403, body_ex)
                    self.assertIn("budget exhausted", body_ex["error"].lower())

                # Verify HTTP server handler enforces HTTP_SOCKET_READ_TIMEOUT.
                assert broker._http_server is not None
                self.assertEqual(
                    getattr(broker._http_server.RequestHandlerClass, "timeout", None),
                    broker_mod.HTTP_SOCKET_READ_TIMEOUT,
                )
            finally:
                broker.close()

    def test_10_critic_regressions_roundtrip_stage_dense_blind_legacy_reloc_dedup(self) -> None:
        # 1) auto_action_monotonicity=True save/reload round-trip preserves exact sign & magnitude (real PyTorch).
        torch_py = _find_torch_python()
        if torch_py is not None:
            rt_script = _worker_loader_preamble() + r"""
import json, tempfile
from pathlib import Path
import numpy as np

rng = np.random.default_rng(19)
n = 160
u = rng.normal(size=n)
y = np.zeros(n, dtype=np.float64)
for i in range(1, n):
    y[i] = 0.5 * y[i - 1] + 2.0 * u[i] + rng.normal(0.0, 0.1)
hist = y[:, None]
fut = u[:, None]
spec = {
    "targets": ["y"],
    "horizons": [1],
    "step": "1h",
    "season_steps": 1,
    "known_future_columns": ["u_act"],
    "known_future_specs": [{"name": "u_act", "role": "action"}],
}
cfg = {"lookback": 10, "epochs": 12, "auto_action_monotonicity": True}
direct = wm._fit_sequence_estimator(
    "dlinear_revin", hist, spec, device="cpu", config=cfg, seed=0, future=fut, future_columns=["u_act"]
)
p0_d = float(wm._predict_sequence_entry(direct, hist[-16:], future=np.array([[0.0]]), future_columns=["u_act"])[0, 0])
p1_d = float(wm._predict_sequence_entry(direct, hist[-16:], future=np.array([[3.0]]), future_columns=["u_act"])[0, 0])
delta_direct = p1_d - p0_d

with tempfile.TemporaryDirectory() as tmp:
    saved = wm._save_standalone_artifact(
        "dlinear_revin",
        "sequence_forecaster",
        {"history": hist, "future": fut},
        Path(tmp),
        device="cpu",
        config=cfg,
        seed=0,
        spec=spec,
    )
    assert saved["config"].get("action_monotonicity") == [[1]], saved["config"]
    manifest = {
        "digest": "d" * 64,
        "weights_sha256": "w" * 64,
        "kind": "sequence_forecaster",
        "trainer": "dlinear_revin",
        "config": saved["config"],
        "feature_schema": {},
    }
    wm._ARTIFACT_MODEL_LRU.clear()
    out0, _ = wm._predict_from_artifact(
        Path(saved["weights_path"]),
        manifest,
        {"history_tail": hist[-16:], "future": np.array([[0.0]])},
        device="cpu",
        spec=spec,
        future_columns=["u_act"],
    )
    out1, _ = wm._predict_from_artifact(
        Path(saved["weights_path"]),
        manifest,
        {"history_tail": hist[-16:], "future": np.array([[3.0]])},
        device="cpu",
        spec=spec,
        future_columns=["u_act"],
    )
    delta_reloaded = float(out1["forecasts"][0, 0] - out0["forecasts"][0, 0])

    # Also verify partitioned torch_seq auto_action_monotonicity=True save/reload round-trip!
    spec_h = {
        "targets": ["y"],
        "horizons": [1],
        "step": "1h",
        "season_steps": 1,
        "known_future_columns": ["u_act"],
        "known_future_specs": [{"name": "u_act", "role": "action"}],
    }
    spec_d = {
        "targets": ["y"],
        "horizons": [1],
        "step": "1d",
        "season_steps": 1,
        "known_future_columns": ["u_act"],
        "known_future_specs": [{"name": "u_act", "role": "action"}],
    }
    u_neg = rng.normal(size=n)
    y_neg = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        y_neg[i] = 0.5 * y_neg[i - 1] - 2.0 * u_neg[i] + rng.normal(0.0, 0.1)
    hist_neg = y_neg[:, None]
    fut_neg = u_neg[:, None]
    part_dir = Path(tmp) / "part"
    part_dir.mkdir(parents=True, exist_ok=True)
    spec_part_p = {
        **spec_h,
        "series_partitions": [
            {"step": "1h", "horizons": [1], "season_steps": 1},
            {"step": "1d", "horizons": [1], "season_steps": 1},
        ],
    }
    saved_p = wm._save_standalone_artifact(
        "dlinear_revin",
        "sequence_forecaster",
        {"history_0": hist, "history_1": hist_neg, "future_0": fut, "future_1": fut_neg},
        part_dir,
        device="cpu",
        config=cfg,
        seed=0,
        spec=spec_part_p,
    )
    parts_meta = saved_p["config"].get("partitions") or []
    assert len(parts_meta) == 2, parts_meta
    mono_by_step = {p["step"]: p.get("action_monotonicity") for p in parts_meta}
    assert mono_by_step.get("1h") == [[1]], mono_by_step
    assert mono_by_step.get("1d") == [[-1]], mono_by_step
    manifest_p = {
        "digest": "p" * 64,
        "weights_sha256": "q" * 64,
        "kind": "sequence_forecaster",
        "trainer": "dlinear_revin",
        "config": saved_p["config"],
        "feature_schema": {},
    }
    wm._ARTIFACT_MODEL_LRU.clear()
    po0_h, _ = wm._predict_from_artifact(
        Path(saved_p["weights_path"]), manifest_p, {"history_tail": hist[-16:], "future": np.array([[0.0]])},
        device="cpu", spec=spec_h, future_columns=["u_act"],
    )
    po1_h, _ = wm._predict_from_artifact(
        Path(saved_p["weights_path"]), manifest_p, {"history_tail": hist[-16:], "future": np.array([[3.0]])},
        device="cpu", spec=spec_h, future_columns=["u_act"],
    )
    po0_d, _ = wm._predict_from_artifact(
        Path(saved_p["weights_path"]), manifest_p, {"history_tail": hist_neg[-16:], "future": np.array([[0.0]])},
        device="cpu", spec=spec_d, future_columns=["u_act"],
    )
    po1_d, _ = wm._predict_from_artifact(
        Path(saved_p["weights_path"]), manifest_p, {"history_tail": hist_neg[-16:], "future": np.array([[3.0]])},
        device="cpu", spec=spec_d, future_columns=["u_act"],
    )
    part_delta_pos = float(po1_h["forecasts"][0, 0] - po0_h["forecasts"][0, 0])
    part_delta_neg = float(po1_d["forecasts"][0, 0] - po0_d["forecasts"][0, 0])
print(json.dumps({
    "delta_direct": delta_direct,
    "delta_reloaded": delta_reloaded,
    "part_delta_pos": part_delta_pos,
    "part_delta_neg": part_delta_neg,
}))
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = str(_SRC_ROOT)
            proc = subprocess.run(
                [str(torch_py), "-c", rt_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out_rt = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertGreater(out_rt["delta_direct"], 0.1)
            self.assertAlmostEqual(out_rt["delta_reloaded"], out_rt["delta_direct"], places=4)
            self.assertGreater(out_rt["part_delta_pos"], 0.1)
            self.assertLess(out_rt["part_delta_neg"], -0.1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                # 2a & 2b) stage_dense must NOT misroute all-zero segment partitions OR distort 1-NaN short tails!
                rng = np.random.default_rng(29)
                t_g0 = np.arange(80, dtype=np.float64)
                y_g0 = 300.0 + 10.0 * np.sin(t_g0 / 5.0) + rng.normal(0.0, 0.2, size=t_g0.size)
                y_g1 = 50.0 + 5.0 * np.cos(t_g0 / 5.0) + rng.normal(0.0, 0.2, size=t_g0.size)
                seg_g1 = np.concatenate([np.zeros(40, dtype=np.int64), np.ones(40, dtype=np.int64)])
                spec_part = {"targets": ["y"], "horizons": [1], "step": "1h", "season_steps": 1}
                seq_items = [
                    {
                        "task_id": "t_noseg",
                        "values": y_g0[:, None],
                        "columns": ["y"],
                        "spec": spec_part,
                    },
                    {
                        "task_id": "t_seg",
                        "values": y_g1[:, None],
                        "columns": ["y"],
                        "segment_id": seg_g1,
                        "spec": spec_part,
                    },
                ]
                seq_payload, _ci, seq_schema = seq_feat.build_sequence_train_payload(seq_items)
                art_seq = broker.train_standalone(
                    name="part_seq_stage",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data=seq_payload,
                    feature_schema=seq_schema,
                    config={"lookback": 20},
                    train_tasks=["t_noseg", "t_seg"],
                    seed=0,
                )

                # 2a: All-zero full_seg with short early origins (end < tail_len) must route to has_segments=False!
                fit_short = y_g0[:10, None]
                stg_short = y_g0[10:22, None]
                fit_seg_z = np.zeros(10, dtype=np.int64)
                stg_seg_z = np.zeros(12, dtype=np.int64)
                warmed_2a = broker.warmup_artifact_stage(
                    art_seq["digest"],
                    stage="val",
                    columns=["y"],
                    fit_values=fit_short,
                    stage_values=stg_short,
                    spec=spec_part,
                    fit_segment_id=fit_seg_z,
                    stage_segment_id=stg_seg_z,
                )
                for pos_check in (0, 5, 8, 11):
                    h_direct = np.vstack([fit_short, stg_short[: pos_check + 1]])
                    s_direct = np.concatenate([fit_seg_z, stg_seg_z[: pos_check + 1]])
                    fc_direct, _ = broker.predict_artifact(
                        art_seq["digest"],
                        {"history_tail": h_direct, "segment_id": s_direct},
                        spec=spec_part,
                        columns=["y"],
                    )
                    np.testing.assert_allclose(
                        warmed_2a["forecasts"][pos_check, 0, :],
                        fc_direct["y"],
                        atol=1e-9,
                    )

                # 2b: No segment_id with length 19 < tail_len=20 must match direct single-origin bit-for-bit!
                fit_18 = y_g0[:18, None]
                stg_5 = y_g0[18:23, None]
                warmed_2b = broker.warmup_artifact_stage(
                    art_seq["digest"],
                    stage="val",
                    columns=["y"],
                    fit_values=fit_18,
                    stage_values=stg_5,
                    spec=spec_part,
                )
                for pos_check in (0, 1, 2):
                    h_direct = np.vstack([fit_18, stg_5[: pos_check + 1]])
                    fc_direct, _ = broker.predict_artifact(
                        art_seq["digest"],
                        {"history_tail": h_direct},
                        spec=spec_part,
                        columns=["y"],
                    )
                    np.testing.assert_allclose(
                        warmed_2b["forecasts"][pos_check, 0, :],
                        fc_direct["y"],
                        atol=1e-9,
                    )

                # 3a) _resolve_control_blind_indices fails CLOSED on partial/unknown future_specs!
                blind_partial_env = worker_mod._resolve_control_blind_indices(
                    True,
                    2,
                    [],
                    future_columns=["ambient_temp", "mystery_u"],
                    future_specs=[
                        {"name": "ambient_temp", "role": "environment"},
                        {"name": "mystery_u", "role": ""},
                    ],
                )
                self.assertEqual(blind_partial_env, [1])

                blind_partial_act = worker_mod._resolve_control_blind_indices(
                    True,
                    2,
                    [0],
                    future_columns=["u_heat", "mystery_u"],
                    future_specs=[
                        {"name": "u_heat", "role": "action"},
                        {"name": "mystery_u", "role": ""},
                    ],
                )
                self.assertEqual(blind_partial_act, [0, 1])

                # Named spec at index 0 must NEVER apply positionally to a differently named column!
                blind_reordered = worker_mod._resolve_control_blind_indices(
                    True,
                    2,
                    [],
                    future_columns=["mystery_u", "ambient_temp"],
                    future_specs=[{"name": "ambient_temp", "role": "environment"}],
                )
                self.assertEqual(blind_reordered, [0])

                # 3b) Track-1 ONNX enforces spec['bounds'] even when input key is custom 'x' (no history key)!
                onnx_path = root / "bounds_only.onnx"
                onnx_path.write_bytes(b"FAKE_ONNX")

                class _NegOrt:
                    def run(self, _out: Any, _feeds: Any) -> list[np.ndarray]:
                        return [np.array([[-50.0]], dtype=np.float32)]

                loaded_neg = {
                    "kind": "onnx",
                    "session": _NegOrt(),
                    "inputs": [("x", "tensor(float)", [1, 3])],
                    "uses_torch": False,
                    "output_kind": "array",
                    "output_layout": "targets_first",
                    "manifest_kind": "onnx_regressor",
                    "trained_targets": ["y"],
                    "trained_horizons": [1],
                    "device_used": "cpu",
                }
                manifest_neg = {
                    "digest": "e" * 64,
                    "weights_sha256": "f" * 64,
                    "kind": "onnx_regressor",
                    "trainer": "custom_onnx",
                    "config": {"targets": ["y"]},
                    "feature_schema": {},
                }
                with mock.patch.object(worker_mod, "_load_artifact_model_cached", return_value=loaded_neg):
                    out_neg, _ = worker_mod._predict_from_artifact(
                        onnx_path,
                        manifest_neg,
                        {"x": np.array([[1.0, 2.0, 3.0]], dtype=np.float64)},
                        device="cpu",
                        spec={"targets": ["y"], "horizons": [1], "bounds": {"y": [0.0, 100.0]}},
                    )
                self.assertAlmostEqual(float(out_neg["predictions"].reshape(-1)[0]), 0.0, places=6)

                # 4) Legacy pre-V26 relocated registry.json (stale local_path, no rel_path) resolves in ALL modes!
                reloc_root = root / "legacy_reloc"
                model_slug = reloc_root / "amazon__chronos-2"
                model_slug.mkdir(parents=True)
                (model_slug / "config.json").write_text('{"model_type":"chronos2"}\n', encoding="utf-8")
                legacy_reg = {
                    "schema": acquire_mod.ACQUIRED_REGISTRY_SCHEMA,
                    "models": {
                        "amazon/chronos-2": {
                            "repo_id": "amazon/chronos-2",
                            "local_path": "/old/relocated/root/amazon__chronos-2",
                            "files_count": 1,
                        },
                        "evil/escape": {
                            "repo_id": "evil/escape",
                            "local_path": "/etc/passwd",
                            "files_count": 1,
                        },
                    },
                    "packages": {},
                }
                (reloc_root / "registry.json").write_text(json.dumps(legacy_reg), encoding="utf-8")
                shim_leg = _load_installed_shim(root / "ws_legacy", "_test_v26_shim_legacy_reloc")
                with mock.patch.dict(
                    os.environ,
                    {
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(reloc_root),
                        shim_mod.JUDGE_RPC_ENV: "0",
                        broker_mod.BROKER_URL_ENV: "",
                        broker_mod.BROKER_TOKEN_ENV: "",
                    },
                    clear=False,
                ):
                    # Local mode resolves canonical in-root slug cleanly!
                    got_local = shim_leg.acquired_model_path("amazon/chronos-2")
                    self.assertEqual(Path(got_local).resolve(), model_slug.resolve())
                    # Malicious entry with NO valid in-root dir STILL raises escape error!
                    with self.assertRaises(shim_leg.ModelToolError) as err_esc:
                        shim_leg.acquired_model_path("evil/escape")
                    self.assertIn("escapes", str(err_esc.exception))
                    # Broker _list_acquired_payload backfills verified rel_path for HTTP & judge modes!
                    acq_payload = broker._list_acquired_payload()
                    c2_entry = next(m for m in acq_payload["models"] if m["repo_id"] == "amazon/chronos-2")
                    self.assertEqual(c2_entry.get("rel_path"), "amazon__chronos-2")

                # 5) train_standalone _gen_train_dedup distinguishes different feature_schema!
                x_d = rng.normal(size=(30, 2))
                y_d = x_d[:, 0] + 1.0
                m_fs1 = broker.train_standalone(
                    name="dedup_fs",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_d, "y_train": y_d},
                    feature_schema={"schema_tag": "v1"},
                    train_tasks=["t1"],
                    created_by_run="run_fs",
                    created_by_gen=2,
                    seed=0,
                )
                m_fs2 = broker.train_standalone(
                    name="dedup_fs",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_d, "y_train": y_d},
                    feature_schema={"schema_tag": "v2"},
                    train_tasks=["t1"],
                    created_by_run="run_fs",
                    created_by_gen=2,
                    seed=0,
                )
                self.assertEqual(m_fs1["feature_schema"], {"schema_tag": "v1"})
                self.assertEqual(m_fs2["feature_schema"], {"schema_tag": "v2"})
                self.assertNotEqual(m_fs1["digest"], m_fs2["digest"])

                # 6a) _load_tirex2 caches CPU fallback under req_key too so 2nd call hits cache without reloading!
                load_calls = {"n": 0}

                class _FakeLoad2:
                    def __call__(self, _src: str, device: str = "cpu") -> Any:
                        load_calls["n"] += 1
                        if device != "cpu":
                            raise RuntimeError("no cuda")
                        return object()

                fake_t2 = mock.MagicMock()
                fake_t2.load_model = _FakeLoad2()
                fake_t2.TimeseriesType = object()
                worker_mod._MODEL_CACHE.clear()
                worker_mod._MODEL_DEVICE_USED.clear()
                worker_mod._MODEL_HF_FALLBACK_INFO.clear()
                try:
                    with (
                        mock.patch.dict(sys.modules, {"tirex2": fake_t2}),
                        mock.patch.object(worker_mod, "_resolve_acquired_hf_source", return_value="NX-AI/TiRex-2"),
                    ):
                        r1 = worker_mod._load_tirex2("cuda")
                        calls_after_first = load_calls["n"]
                        r2 = worker_mod._load_tirex2("cuda")
                        self.assertIs(r1, r2)
                        self.assertEqual(load_calls["n"], calls_after_first)
                        self.assertEqual(worker_mod._MODEL_DEVICE_USED.get("tirex2::cuda"), "cpu")
                finally:
                    worker_mod._MODEL_CACHE.clear()
                    worker_mod._MODEL_DEVICE_USED.clear()
                    worker_mod._MODEL_HF_FALLBACK_INFO.clear()
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
