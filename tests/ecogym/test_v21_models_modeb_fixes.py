"""Comprehensive regression tests for V21 Mode B model runtime fixes.

Covers:
1. [P0] Shared zero-leakage tabular featurizer (``tabular_features.py``):
   - Bit-for-bit train/serve feature parity (full history, short tail, shuffled future columns).
   - Per-column future exogenous/action slots (fixes V20's 8-env scalar averaging bug).
   - Cross-domain role-semantic exog/future + strict ``control_blind`` invariance + legacy V1 compat.
2. [P0] Shared physical post-processing (``apply_physical_postprocess``):
   - Exact ``0.0`` preservation on constant-zero non-negative target segments (including ``segment_id`` isolation).
   - Non-interference on signed targets (``lo < 0``) and decaying non-zero tails.
   - Strict ``spec["bounds"]`` clipping across dict, 1D, 2D, and 3D batched layouts.
3. [P0] End-to-end train/serve parity in ``predict_artifact`` (``worker_main.py`` + ``broker.py`` + ``client_shim.py``):
   - Eliminates Run #4 HTTP 500 ``(60, 20) vs (1, 57)`` crash on raw ``(history_df, future, spec)`` calls.
   - Works for DataFrame, dict, 3D batched arrays, embedded ``attrs["segment_id"]``, and ``spec=None``.
   - 100% backward compatibility for legacy ``{"X_test": X}``, ``sandbox_py``, and sequence artifacts.
   - Standalone ``worker_main.py`` import without ``ecogym`` on ``PYTHONPATH``.
4. [P0/P1] ``_fit_pytorch_tabm`` 100% full-data prefix refit + standalone ``realmlp`` quality + ``pytabkit``:
   - Causal Phase-1 validation + Phase-2 100% refit for ``best_epoch`` epochs with budget & NaN fallbacks.
   - Standalone ``realmlp``/``tabm`` multi-head ensemble defaults (no ``k_ensemble=1`` downgrade).
   - In-template ``fit_tabular("realmlp" | "tabm")`` with ``pytabkit`` on CUDA/CPU without silent fallback.
   - Real PyTorch end-to-end refit + SafeTensors artifact ``predict_artifact`` round-trip.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

_MODELS_DIR = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "episodes" / "models"
try:
    from ecogym.episodes.models import broker as broker_mod
    from ecogym.episodes.models import client_shim as shim_mod
    from ecogym.episodes.models import tabular_features as tf
    from ecogym.episodes.models import worker_main
    from ecogym.episodes.models.artifacts import ArtifactStore
    from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext

    _HAS_HOST_ECOGYM = True
except ImportError:
    # Isolated Python 3.10 model-venv (e.g. py310 with real PyTorch): load standalone modules directly!
    if str(_MODELS_DIR) not in sys.path:
        sys.path.insert(0, str(_MODELS_DIR))
    import tabular_features as tf  # type: ignore[import-not-found,no-redef]
    import worker_main  # type: ignore[import-not-found,no-redef]

    broker_mod = None  # type: ignore[assignment]
    shim_mod = None  # type: ignore[assignment]
    ArtifactStore = None  # type: ignore[assignment,misc]
    ModelToolsConfig = None  # type: ignore[assignment,misc]
    ModelToolsContext = None  # type: ignore[assignment,misc]
    _HAS_HOST_ECOGYM = False

try:
    import torch as _REAL_TORCH  # type: ignore[import-not-found]

    _HAS_TORCH = True
except Exception:
    _REAL_TORCH = None
    _HAS_TORCH = False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_PY310_TORCH_EXE = Path(
    os.environ.get("ECOGYM_TEST_TORCH_PYTHON")
    or (Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
)


class _MiniDataFrame:
    """Minimal pandas-compatible DataFrame stub supporting ``.attrs``, ``.columns``, and ``.to_numpy``."""

    def __init__(self, data: dict[str, Any], *, attrs: dict[str, Any] | None = None) -> None:
        self._data: dict[str, list[Any]] = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.attrs: dict[str, Any] = dict(attrs or {})

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, cols: Any) -> Any:
        if isinstance(cols, (list, tuple)):
            return _MiniDataFrame({c: self._data[c] for c in cols}, attrs=self.attrs)
        return np.asarray(self._data[cols])

    def select_dtypes(self, include: Any = None) -> _MiniDataFrame:
        keep: dict[str, list[Any]] = {}
        for col, vals in self._data.items():
            if not vals or all(isinstance(v, (int, float, bool, np.number, np.bool_)) for v in vals):
                keep[col] = vals
        return _MiniDataFrame(keep, attrs=self.attrs)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        cols = [np.asarray(self._data[c], dtype=dtype) for c in self.columns]
        arr = np.column_stack(cols)
        return arr.copy() if copy else arr


def _load_installed_shim(tmp_dir: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(tmp_dir)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_multienv_prefix_item(
    task_id: str = "task_a",
    *,
    n_rows: int = 80,
    n_targets: int = 4,
    n_exog: int = 16,
    n_env_fut: int = 8,
    horizons: tuple[int, ...] = (1, 2, 4),
    season_steps: int = 1,
    seed: int = 0,
    zero_target_idx: int | None = None,
    with_segments: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_names = [f"y_{i}" for i in range(n_targets)]
    e_names = [f"ex_{i}" for i in range(n_exog)]
    cols = [*t_names, *e_names]
    vals = rng.normal(2.0, 0.5, size=(n_rows, len(cols)))
    for i in range(n_targets):
        vals[:, i] = np.clip(np.cumsum(rng.normal(0.0, 0.1, size=n_rows)) + 3.0 + i, 0.0, 20.0)
    if zero_target_idx is not None:
        vals[:, zero_target_idx] = 0.0

    max_h = max(horizons)
    act_col = "act_0"
    env_fcols = [f"env_fut_{i}" for i in range(n_env_fut)]
    fcols = [act_col, *env_fcols]
    fit_fut = rng.normal(0.0, 1.0, size=(n_rows, max_h, len(fcols)))
    # Inject distinct directional signals per future env column into target 0
    for r in range(n_rows - max_h):
        vals[r + 1, 0] = np.clip(
            vals[r, 0] + 0.3 * fit_fut[r, 0, 1] - 0.3 * fit_fut[r, 0, 2] + 0.1 * fit_fut[r, 0, 0],
            0.0,
            20.0,
        )

    col_specs = [
        {"name": name, "role": "target" if name in t_names else "state"}
        for name in cols
    ]
    fut_specs = [
        {"name": act_col, "role": "action"},
        *[{"name": c, "role": "environment"} for c in env_fcols],
    ]
    spec: dict[str, Any] = {
        "task": task_id,
        "targets": list(t_names),
        "horizons": list(horizons),
        "season_steps": season_steps,
        "bounds": {t: [0.0, 20.0] for t in t_names},
        "columns": col_specs,
        "known_future_columns": list(fcols),
        "known_future_specs": fut_specs,
    }
    item: dict[str, Any] = {
        "task_id": task_id,
        "stage": "calibration_fit_prefix",
        "columns": cols,
        "values": vals,
        "spec": spec,
        "future_columns": fcols,
        "fit_future": fit_fut,
    }
    if with_segments:
        seg = np.repeat(np.arange(4, dtype=np.int64), n_rows // 4)
        if seg.size < n_rows:
            seg = np.concatenate([seg, np.full(n_rows - seg.size, 3, dtype=np.int64)])
        item["segment_id"] = seg
    return item


def _make_refit_fake_torch(
    *,
    device_type: str = "cuda",
    val_losses: list[float] | None = None,
    refit_nan_epoch: int | None = None,
) -> tuple[types.ModuleType, dict[str, Any]]:
    """Lightweight deterministic fake torch tracking both Phase-1 early-stopping and Phase-2 refit."""

    tracker: dict[str, Any] = {
        "net_builds": 0,
        "train_epochs_by_net": [],
        "n_rows_seen_by_net": [],
        "item_calls_in_batch": 0,
        "in_batch": False,
        "loaded_states": [],
        "lr_history": [],
    }

    class _FakeDevice:
        def __init__(self, spec_str: Any) -> None:
            s = str(spec_str).lower()
            self.type = "cuda" if s.startswith("cuda") else ("mps" if s.startswith("mps") else s.split(":")[0])
            self._spec = s

        def __str__(self) -> str:
            return self._spec

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, *, device: Any = None, is_loss: bool = False) -> None:
            raw = np.asarray(arr)
            self._arr = raw if np.issubdtype(raw.dtype, np.integer) else np.asarray(raw, dtype=np.float32)
            self.device = device or _FakeDevice(device_type)
            self._is_loss = is_loss

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def __len__(self) -> int:
            return int(self._arr.shape[0])

        def __getitem__(self, idx: Any) -> _FakeTensor:
            sel = self._arr[idx._arr] if isinstance(idx, _FakeTensor) else self._arr[idx]
            return _FakeTensor(sel, device=self.device)

        def to(self, dev: Any) -> _FakeTensor:
            return _FakeTensor(self._arr.copy(), device=dev)

        def cpu(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy(), device=_FakeDevice("cpu"))

        def detach(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy(), device=self.device, is_loss=self._is_loss)

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy(), device=self.device, is_loss=self._is_loss)

        def numpy(self) -> np.ndarray:
            return self._arr.copy()

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=dim), device=self.device)

        def expand_as(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.broadcast_to(self._arr, other.shape).copy(), device=self.device)

        def mean(self, dim: int | None = None) -> _FakeTensor:
            return _FakeTensor(np.asarray(np.mean(self._arr, axis=dim), dtype=np.float32), device=self.device)

        def backward(self) -> None:
            return None

        def item(self) -> float:
            if tracker["in_batch"]:
                tracker["item_calls_in_batch"] += 1
                raise AssertionError(".item() must never be called inside a mini-batch loop")
            return float(np.asarray(self._arr).reshape(-1)[0])

        def __add__(self, other: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr + rhs, device=self.device, is_loss=self._is_loss)

        def __mul__(self, other: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr * rhs, device=self.device, is_loss=self._is_loss)

        def __truediv__(self, other: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr / rhs, device=self.device, is_loss=self._is_loss)

    class _FakeModule:
        def __init__(self, out_dim: int = 1, k_ens: int = 4) -> None:
            self.net_id = tracker["net_builds"]
            tracker["net_builds"] += 1
            tracker["train_epochs_by_net"].append(0)
            tracker["n_rows_seen_by_net"].append(0)
            self.out_dim = out_dim
            self.k_ens = k_ens
            self.training = True
            self._w = _FakeTensor(np.array([0.0], dtype=np.float32))
            self._epoch_rows = 0

        def to(self, dev: Any) -> _FakeModule:
            self._dev = dev
            return self

        def train(self) -> None:
            self.training = True

        def eval(self) -> None:
            self.training = False

        def parameters(self) -> list[_FakeTensor]:
            return [self._w]

        def state_dict(self) -> dict[str, _FakeTensor]:
            return {"weight": self._w.clone()}

        def load_state_dict(self, sd: dict[str, _FakeTensor]) -> None:
            self._w = sd["weight"].clone()
            tracker["loaded_states"].append((self.net_id, float(self._w.numpy()[0])))

        def __call__(self, x: _FakeTensor) -> _FakeTensor:
            bs = int(x.shape[0])
            if self.training:
                tracker["in_batch"] = True
                tracker["n_rows_seen_by_net"][self.net_id] += bs
            out = np.zeros((bs, self.k_ens, self.out_dim), dtype=np.float32) + float(self._w.numpy()[0])
            return _FakeTensor(out, device=x.device)

    class _FakeOpt:
        def __init__(self, params: list[_FakeTensor], lr: float = 1e-3, weight_decay: float = 0.0) -> None:
            self._params = list(params)
            self.param_groups = [{"lr": lr, "weight_decay": weight_decay}]
            self._last_net_id = tracker["net_builds"] - 1

        def zero_grad(self, set_to_none: bool = False) -> None:
            return None

        def step(self) -> None:
            tracker["in_batch"] = False
            tracker["lr_history"].append(float(self.param_groups[0]["lr"]))

    class _FakeLoss:
        def __init__(self, beta: float = 0.5) -> None:
            self._val_i = 0

        def __call__(self, pred: _FakeTensor, tgt: _FakeTensor) -> _FakeTensor:
            net_id = tracker["net_builds"] - 1
            if pred.ndim == 3:
                # Training batch
                cur_ep = tracker["train_epochs_by_net"][net_id]
                if net_id >= 1 and refit_nan_epoch is not None and cur_ep == refit_nan_epoch:
                    return _FakeTensor(np.array([float("nan")], dtype=np.float32), is_loss=True)
                return _FakeTensor(np.array([0.25], dtype=np.float32), is_loss=True)
            # Validation call
            vlist = val_losses or [0.8, 0.4, 0.2, 0.3, 0.4, 0.5]
            lv = vlist[min(self._val_i, len(vlist) - 1)]
            self._val_i += 1
            return _FakeTensor(np.array([lv], dtype=np.float32), is_loss=True)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn_utils = types.ModuleType("torch.nn.utils")
    fake_optim = types.ModuleType("torch.optim")
    fake_cuda = types.SimpleNamespace(is_available=lambda: device_type == "cuda", manual_seed_all=lambda _s: None)

    def _randperm(n: int, device: Any = None) -> _FakeTensor:
        net_id = tracker["net_builds"] - 1
        tracker["train_epochs_by_net"][net_id] += 1
        # Increment current net's weight marker by +1.0 per epoch so we can verify exact epoch state!
        if tracker["_active_net"] is not None:
            tracker["_active_net"]._w = _FakeTensor(
                np.array([float(tracker["train_epochs_by_net"][net_id])], dtype=np.float32)
            )
        return _FakeTensor(np.arange(n, dtype=np.int64), device=device)

    tracker["_active_net"] = None
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.device = _FakeDevice  # type: ignore[attr-defined]
    fake_torch.tensor = lambda arr, dtype=None, device=None: _FakeTensor(np.asarray(arr), device=device)  # type: ignore[attr-defined]
    fake_torch.randperm = _randperm  # type: ignore[attr-defined]
    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _s: None  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_nn.SmoothL1Loss = _FakeLoss  # type: ignore[attr-defined]
    fake_nn_utils.clip_grad_norm_ = lambda _p, _m: 0.0  # type: ignore[attr-defined]
    fake_nn.utils = fake_nn_utils  # type: ignore[attr-defined]
    fake_optim.AdamW = _FakeOpt  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]
    fake_torch.optim = fake_optim  # type: ignore[attr-defined]
    fake_torch._FakeModule = _FakeModule  # type: ignore[attr-defined]
    fake_torch._fake_submodules = {  # type: ignore[attr-defined]
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.utils": fake_nn_utils,
        "torch.optim": fake_optim,
    }
    return fake_torch, tracker


class V21ModelsModeBFixesTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Shared tabular featurizer: parity, per-column future, control-blind, V1 compat
    # ------------------------------------------------------------------
    def test_01_tabular_features_train_serve_parity_and_per_column_future(self) -> None:
        item = _make_multienv_prefix_item(task_id="suite_t1", n_rows=70, n_env_fut=8, seed=7)
        x_tr, y_tr, schema = tf.build_tabular_train_dataset([item])

        self.assertEqual(schema["tabular_feature_version"], tf.TABULAR_FEATURE_VERSION)
        self.assertEqual(schema["feature_dim"], x_tr.shape[1])
        # All 8 env future columns and 1 action future column keep dedicated slots (zero scalar collapse!)
        self.assertEqual(schema["role_future_slots"]["action"], 1)
        self.assertEqual(schema["role_future_slots"]["environment"], 8)
        self.assertEqual(schema["role_future_slots"]["state"], 0)
        self.assertEqual(schema["role_future_slots"]["other"], 0)
        self.assertEqual(len(schema["shared_future_columns"]["environment"]), 8)
        self.assertTrue(np.all(np.isfinite(x_tr)))
        self.assertTrue(np.all(np.isfinite(y_tr)))

        # Verify exact bit-for-bit train/serve parity at an interior training origin idx
        vals = item["values"]
        cols = item["columns"]
        fcols = item["future_columns"]
        fit_fut = item["fit_future"]
        spec = item["spec"]
        idx = 40
        horizons = spec["horizons"]
        targets = spec["targets"]

        x_full, _row_meta, meta_info = tf.featurize_tabular_inference(
            vals[: idx + 1],
            future=fit_fut[idx],
            spec=spec,
            feature_schema=schema,
            history_columns=cols,
            future_columns=fcols,
        )
        self.assertEqual(meta_info["n_origins"], 1)
        self.assertEqual(x_full.shape, (len(targets) * len(horizons), schema["feature_dim"]))

        # Locate exact matching row for (target=y_0, h=1, idx=40) in x_tr:
        # For y_0 and h=1, idx starts at max(2, 70 - 1 - 512) = 2, so offset = idx - 2 = 38.
        train_row_idx = idx - 2
        np.testing.assert_allclose(x_full[0], x_tr[train_row_idx], rtol=0.0, atol=1e-12)

        # Short 20-row history tail MUST also match bit-for-bit (saved prefix stats prevent tail skew!)
        x_tail, _, _ = tf.featurize_tabular_inference(
            vals[idx - 19 : idx + 1],
            future=fit_fut[idx],
            spec=spec,
            feature_schema=schema,
            history_columns=cols,
            future_columns=fcols,
        )
        np.testing.assert_allclose(x_tail, x_full, rtol=0.0, atol=1e-12)

        # Shuffled future DataFrame column order MUST match bit-for-bit (matched by shared_future_columns!)
        rev_fcols = list(reversed(fcols))
        fut_df_rev = _MiniDataFrame({c: fit_fut[idx, :, fcols.index(c)] for c in rev_fcols})
        x_shuf, _, _ = tf.featurize_tabular_inference(
            vals[idx - 19 : idx + 1],
            future=fut_df_rev,
            spec=spec,
            feature_schema=schema,
            history_columns=cols,
        )
        np.testing.assert_allclose(x_shuf, x_full, rtol=0.0, atol=1e-12)

        # Zero-mean opposite-sign perturbation on env_fut_0 (+2) & env_fut_1 (-2) MUST change features!
        fut_opp = fit_fut[idx].copy()
        fut_opp[:, 1] += 2.0  # env_fut_0
        fut_opp[:, 2] -= 2.0  # env_fut_1
        x_opp, _, _ = tf.featurize_tabular_inference(
            vals[: idx + 1],
            future=fut_opp,
            spec=spec,
            feature_schema=schema,
            history_columns=cols,
            future_columns=fcols,
        )
        diff_norm = float(np.linalg.norm(x_opp - x_full))
        self.assertGreater(diff_norm, 0.5, "opposite-sign env perturbations must not cancel to zero")

    def test_02_control_blind_cross_domain_and_legacy_v1_57dim_compat(self) -> None:
        # Cross-domain heterogeneous pair (season=24 vs season=1 + disjoint column names)
        rng = np.random.default_rng(13)
        n1 = 96
        t1_cols = ["temp_s", "hum_s", "ctrl_a", "ctrl_b", "env_a"]
        t1_vals = np.column_stack([
            20.0 + 3.0 * np.sin(2.0 * math.pi * np.arange(n1) / 24.0) + rng.normal(0.0, 0.2, n1),
            60.0 + 5.0 * np.cos(2.0 * math.pi * np.arange(n1) / 24.0) + rng.normal(0.0, 0.3, n1),
            rng.normal(0.0, 1.0, n1),
            rng.normal(0.0, 1.0, n1),
            rng.normal(10.0, 2.0, n1),
        ])
        t1_fcols = ["ctrl_a", "ctrl_b", "nwp_a", "nwp_b"]
        t1_ffut = rng.normal(0.0, 1.0, size=(n1, 6, len(t1_fcols)))
        item1 = {
            "task_id": "dom_periodic",
            "stage": "calibration_fit_prefix",
            "columns": t1_cols,
            "values": t1_vals,
            "future_columns": t1_fcols,
            "fit_future": t1_ffut,
            "spec": {
                "task": "dom_periodic",
                "targets": ["temp_s", "hum_s"],
                "horizons": [1, 6],
                "season_steps": 24,
                "columns": [
                    {"name": "temp_s", "role": "target"},
                    {"name": "hum_s", "role": "target"},
                    {"name": "ctrl_a", "role": "action"},
                    {"name": "ctrl_b", "role": "action"},
                    {"name": "env_a", "role": "environment"},
                ],
                "known_future_columns": t1_fcols,
                "known_future_specs": [
                    {"name": "ctrl_a", "role": "action"},
                    {"name": "ctrl_b", "role": "action"},
                    {"name": "nwp_a", "role": "forecast"},
                    {"name": "nwp_b", "role": "forecast"},
                ],
            },
        }
        item2 = _make_multienv_prefix_item(
            task_id="dom_episodic", n_rows=64, n_targets=2, n_exog=4, n_env_fut=6,
            horizons=(1, 2), season_steps=1, seed=21, with_segments=True,
        )

        x_cb, _, schema_cb = tf.build_tabular_train_dataset([item1, item2], feature_schema={"control_blind": True})
        self.assertTrue(schema_cb["control_blind"])
        self.assertEqual(schema_cb["role_future_slots"]["action"], 0)
        self.assertEqual(schema_cb["role_future_slots"]["environment"], 6)
        self.assertTrue(schema_cb["role_semantic_exog"])
        self.assertTrue(schema_cb["has_seasonal_features"])

        # Perturbing action future columns by +1e4 MUST produce 0.0 difference under control_blind=True
        fut_a = t1_ffut[50].copy()
        fut_b = fut_a.copy()
        fut_b[:, 0] += 1e4
        fut_b[:, 1] -= 1e4
        xa, _, _ = tf.featurize_tabular_inference(
            t1_vals[:51], future=fut_a, spec=item1["spec"], feature_schema=schema_cb,
            history_columns=t1_cols, future_columns=t1_fcols,
        )
        xb, _, _ = tf.featurize_tabular_inference(
            t1_vals[:51], future=fut_b, spec=item1["spec"], feature_schema=schema_cb,
            history_columns=t1_cols, future_columns=t1_fcols,
        )
        np.testing.assert_array_equal(xa, xb)
        self.assertEqual(xa.shape[1], x_cb.shape[1])

        # Legacy V1 manifest (Run #4 shape: 9 lag + 4 target OH + 16*2 shared_exog + 4*3 role_future = 57)
        v1_item = _make_multienv_prefix_item(task_id="legacy_v1", n_rows=60, n_targets=4, n_exog=16, n_env_fut=8)
        v1_schema = {
            "shared_targets": [f"y_{i}" for i in range(4)],
            "shared_exog": [f"ex_{i}" for i in range(16)],
            "exog_med": [2.0] * 16,
            "exog_std": [0.5] * 16,
            "target_scales": {f"y_{i}": 1.0 for i in range(4)},
            "global_target_scale": 1.0,
            "role_semantic_future": True,
            "role_buckets": list(tf.ROLE_BUCKETS),
            "action_future_slots": 1,
        }
        x_v1, _, info_v1 = tf.featurize_tabular_inference(
            v1_item["values"],
            future=v1_item["fit_future"][-1],
            spec=v1_item["spec"],
            feature_schema=v1_schema,
            history_columns=v1_item["columns"],
            future_columns=v1_item["future_columns"],
        )
        self.assertEqual(x_v1.shape, (4 * 3, 57))
        self.assertEqual(info_v1["feature_dim"], 57)

    # ------------------------------------------------------------------
    # 2. Physical post-processing: exact 0.0 zero-preservation + bounds clipping
    # ------------------------------------------------------------------
    def test_03_apply_physical_postprocess_zero_preservation_and_bounds(self) -> None:
        spec = {
            "targets": ["y_zero", "y_pos", "y_signed", "y_decay"],
            "horizons": [1, 2],
            "bounds": {
                "y_zero": [0.0, 10.0],
                "y_pos": {"min": 0.0, "max": 5.0},
                "y_signed": [-20.0, 60.0],
                "y_decay": [0.0, None],
            },
        }
        # Two segments separated by segment_id: seg 0 has positive y_zero, seg 1 starts identically at 0.0!
        hist_df = _MiniDataFrame(
            {
                "y_zero": [4.0, 5.0, 6.0, 0.0, 0.0],
                "y_pos": [2.0, 2.5, 3.0, 3.2, 3.5],
                "y_signed": [0.0, 0.0, 0.0, 0.0, 0.0],
                "y_decay": [5.0, 3.0, 2.0, 1.0, 0.0],
            },
            attrs={"segment_id": [0, 0, 0, 1, 1]},
        )
        raw_fc = {
            "y_zero": [0.42, -0.15],    # constant-zero segment -> MUST become exact [0.0, 0.0]
            "y_pos": [7.5, -1.2],       # bounds [0, 5] -> MUST clip to [5.0, 0.0]
            "y_signed": [2.5, -25.0],   # lower_bound=-20 < 0 -> MUST NOT force 0.0, clip to [2.5, -20.0]
            "y_decay": [0.8, -0.3],     # tail has std > 0 -> NOT constant zero, clip to [0.8, 0.0]
        }
        clean_fc = tf.apply_physical_postprocess(raw_fc, hist_df, spec)
        assert isinstance(clean_fc, dict)
        self.assertEqual(clean_fc["y_zero"], [0.0, 0.0])
        self.assertEqual(clean_fc["y_pos"], [5.0, 0.0])
        self.assertEqual(clean_fc["y_signed"], [2.5, -20.0])
        self.assertEqual(clean_fc["y_decay"], [0.8, 0.0])

        # Also verify bounds=None still preserves exact 0.0 when entire series is non-negative constant zero
        clean_nobounds = tf.apply_physical_postprocess(
            {"y_z": [0.33, -0.11]},
            {"y_z": [0.0, 0.0, 0.0, 0.0]},
            {"targets": ["y_z"], "horizons": [1, 2]},
        )
        assert isinstance(clean_nobounds, dict)
        self.assertEqual(clean_nobounds["y_z"], [0.0, 0.0])

        # Verify 3D batched (N=2, H=2, T=2) layout post-processing
        hist_3d = np.array(
            [
                [[0.0, 2.0], [0.0, 2.5], [0.0, 3.0]],  # origin 0: target 0 constant-zero
                [[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]],  # origin 1: target 0 positive
            ],
            dtype=np.float64,
        )
        fc_3d = np.array(
            [
                [[0.5, 12.0], [0.4, -1.0]],
                [[0.5, 12.0], [0.4, -1.0]],
            ],
            dtype=np.float64,
        )
        spec_2t = {"targets": ["y_zero", "y_pos"], "horizons": [1, 2], "bounds": {"y_zero": [0, 10], "y_pos": [0, 5]}}
        out_3d = tf.apply_physical_postprocess(
            fc_3d, hist_3d, spec_2t, history_columns=["y_zero", "y_pos"], target_layout="batch_horizons_targets"
        )
        assert isinstance(out_3d, np.ndarray)
        np.testing.assert_array_equal(out_3d[0, :, 0], [0.0, 0.0])
        np.testing.assert_array_equal(out_3d[0, :, 1], [5.0, 0.0])
        np.testing.assert_array_equal(out_3d[1, :, 0], [0.5, 0.4])
        np.testing.assert_array_equal(out_3d[1, :, 1], [5.0, 0.0])

    # ------------------------------------------------------------------
    # 3. End-to-end Run #4 repro: broker + worker_main + client_shim predict_artifact
    # ------------------------------------------------------------------
    @unittest.skipUnless(_HAS_HOST_ECOGYM, "host ecogym broker requires Python 3.11+")
    def test_04_end_to_end_predict_artifact_builtin_tabular_broker_and_shim(self) -> None:
        item = _make_multienv_prefix_item(
            task_id="run4_repro", n_rows=72, n_targets=4, n_exog=16, n_env_fut=8, horizons=(1, 2, 4), seed=42
        )
        x_tr, y_tr, resolved_schema = tf.build_tabular_train_dataset([item])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=store, python_executable=sys.executable
            )
            try:
                art = broker.train_standalone(
                    name="repro_tabular_v2",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=resolved_schema,
                    config={"steps": 15, "hidden_dim": 12},
                    train_tasks=["run4_repro"],
                    seed=0,
                )
                digest = art["digest"]
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                    cache=cache,
                    artifacts=store,
                    broker=broker,
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx)
                env = {
                    broker_mod.BROKER_URL_ENV: sess["url"],
                    broker_mod.BROKER_TOKEN_ENV: sess["token"],
                    shim_mod.JUDGE_RPC_ENV: "0",
                }
                client = _load_installed_shim(root / "ep", "_test_v21_shim_tabular")

                cols = item["columns"]
                fcols = item["future_columns"]
                spec = item["spec"]
                # Build a 60x20 DataFrame (exact Run #4 shape!) where y_3 is constant-zero in current segment
                hist_60 = item["values"][-60:].copy()
                seg_60 = np.array([0] * 50 + [1] * 10, dtype=np.int64)
                hist_60[50:, 3] = 0.0  # y_3 constant zero in segment 1!
                hist_df = _MiniDataFrame(
                    {c: hist_60[:, i] for i, c in enumerate(cols)},
                    attrs={"segment_id": seg_60},
                )
                fut_df = _MiniDataFrame({c: item["fit_future"][-1, :, i] for i, c in enumerate(fcols)})

                with mock.patch.dict(os.environ, env, clear=False):
                    # (a) Exact Run #4 call signature: predict_artifact(digest, history_df, future=fut_df, spec=spec)
                    fc_df = client.predict_artifact(digest, hist_df, future=fut_df, spec=spec)
                    self.assertIsInstance(fc_df, dict)
                    assert isinstance(fc_df, dict)
                    self.assertEqual(sorted(fc_df.keys()), sorted(spec["targets"]))
                    for t_name, preds in fc_df.items():
                        self.assertEqual(len(preds), len(spec["horizons"]))
                        self.assertTrue(all(math.isfinite(v) for v in preds))
                        lo, hi = spec["bounds"][t_name]
                        self.assertTrue(all(lo <= v <= hi for v in preds))
                    # Constant-zero segment on y_3 MUST be exact 0.0!
                    self.assertEqual(fc_df["y_3"], [0.0, 0.0, 0.0])

                    # (b) Calling with spec=None still succeeds using saved trained_targets/trained_horizons!
                    fc_nospec = client.predict_artifact(digest, hist_df, future=fut_df)
                    self.assertIsInstance(fc_nospec, dict)
                    assert isinstance(fc_nospec, dict)
                    self.assertEqual(fc_nospec["y_3"], [0.0, 0.0, 0.0])

                    # (c) Explicit dict payloads ('history' / 'values') match DataFrame call bit-for-bit
                    fc_dict_h = client.predict_artifact(
                        digest, {"history": hist_df, "future": fut_df}, spec=spec
                    )
                    fc_dict_v = client.predict_artifact(
                        digest, {"values": hist_df, "future": fut_df}, spec=spec
                    )
                    for t_name in spec["targets"]:
                        np.testing.assert_allclose(fc_dict_h[t_name], fc_df[t_name], rtol=0.0, atol=1e-12)
                        np.testing.assert_allclose(fc_dict_v[t_name], fc_df[t_name], rtol=0.0, atol=1e-12)

                    # (d) Legacy {'X_test': X} path stays 100% backward compatible and matches reconstruction!
                    x_feat, row_meta, meta_info = tf.featurize_tabular_inference(
                        hist_df, future=fut_df, spec=spec, feature_schema=resolved_schema
                    )
                    raw_res = client.predict_artifact(digest, {"X_test": x_feat})
                    self.assertIsInstance(raw_res, np.ndarray)
                    self.assertEqual(raw_res.shape, (len(row_meta),))
                    reconstructed = tf.reconstruct_tabular_forecasts(
                        raw_res, row_meta, meta_info["targets"], meta_info["horizons"], spec=spec
                    )
                    for t_name in spec["targets"]:
                        np.testing.assert_allclose(reconstructed[t_name], fc_df[t_name], rtol=0.0, atol=1e-12)

                    # (e) Batched 3D (N=2, T=24, C=20) history returns (2, H=3, n_targets=4) with postprocess
                    h_b0 = item["values"][20:44].copy()
                    h_b0[:, 2] = 0.0  # origin 0: y_2 constant zero
                    h_b1 = item["values"][30:54].copy()
                    h_3d = np.stack([h_b0, h_b1], axis=0)
                    f_3d = np.stack([item["fit_future"][43], item["fit_future"][53]], axis=0)
                    out_3d = client.predict_artifact(
                        digest, h_3d, future=f_3d, history_columns=cols, future_columns=fcols, spec=spec
                    )
                    self.assertIsInstance(out_3d, np.ndarray)
                    self.assertEqual(out_3d.shape, (2, 3, 4))
                    np.testing.assert_array_equal(out_3d[0, :, 2], [0.0, 0.0, 0.0])
                    self.assertTrue(np.all((out_3d >= 0.0) & (out_3d <= 20.0)))
            finally:
                broker.close()

    def test_05_worker_main_runs_standalone_without_ecogym_on_pythonpath(self) -> None:
        worker_script = Path(worker_main.__file__).resolve()
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(
            [sys.executable, str(worker_script), "--smoke", "builtin_ridge_mlp", "--device", "cpu"],
            env=clean_env,
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"standalone worker_main failed: stderr={proc.stderr}")
        self.assertIn('"ok": true', proc.stdout.lower())

    # ------------------------------------------------------------------
    # 4. _fit_pytorch_tabm 100% refit + budget/NaN fallbacks
    # ------------------------------------------------------------------
    def test_06_pytorch_tabm_100pct_full_data_refit_and_fallbacks(self) -> None:
        rng = np.random.default_rng(7)
        n_rows = 200
        n_val = round(n_rows * 0.15)  # 30
        n_tr = n_rows - n_val         # 170
        x = rng.normal(0.0, 1.0, size=(n_rows, 4))
        y = rng.normal(0.0, 1.0, size=(n_rows,))
        # Distinct mean shift in last 15% tail so we can verify Phase-1 zero-leakage AND Phase-2 100% inclusion!
        x[n_tr:] += 100.0
        y[n_tr:] += 100.0

        # (a) Default refit_full=True: Phase 1 finds best_epoch=3, Phase 2 refits on 100% (200 rows) for 3 epochs!
        fake_t, tr = _make_refit_fake_torch(val_losses=[0.9, 0.5, 0.2, 0.3, 0.4, 0.5, 0.6])

        def _build_net(_inf: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            m = fake_t._FakeModule(out_dim=out_d, k_ens=k_e)
            tr["_active_net"] = m
            return m

        with (
            mock.patch.dict(sys.modules, fake_t._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_net),
        ):
            entry = worker_main._fit_pytorch_tabm(
                x, y, device="cuda", seed=0, config={"epochs": 30, "patience": 3, "use_cosine_lr": True}
            )

        self.assertEqual(tr["net_builds"], 2)  # Phase 1 net + Phase 2 full-data refit net
        self.assertEqual(int(entry["metrics"]["epochs_ran"]), 6)  # best at ep 3 + 3 bad epochs
        self.assertEqual(int(entry["metrics"]["best_epoch"]), 3)
        self.assertEqual(entry["metrics"]["refit_full"], 1.0)
        self.assertEqual(int(entry["metrics"]["refit_epochs_ran"]), 3)
        self.assertEqual(int(entry["metrics"]["n_train"]), n_tr)
        self.assertEqual(int(entry["metrics"]["n_train_final"]), n_rows)
        self.assertEqual(int(entry["metrics"]["n_val"]), n_val)
        self.assertEqual(tr["train_epochs_by_net"], [6, 3])
        self.assertEqual(tr["n_rows_seen_by_net"], [6 * n_tr, 3 * n_rows])
        self.assertEqual(tr["item_calls_in_batch"], 0)
        # Fresh 100%-prefix scaler reflects all 200 rows (~15.0 mean shift = 0.15 * 100.0)
        self.assertGreater(float(np.mean(entry["mean"])), 10.0)
        self.assertGreater(float(entry["y_mean"][0]), 10.0)

        # (b) refit_full=False: strictly Phase-1 85% causal scaler (ZERO leakage from validation tail!)
        fake_no, tr_no = _make_refit_fake_torch(val_losses=[0.9, 0.5, 0.2, 0.3, 0.4, 0.5])

        def _build_no(_inf: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            m = fake_no._FakeModule(out_dim=out_d, k_ens=k_e)
            tr_no["_active_net"] = m
            return m

        with (
            mock.patch.dict(sys.modules, fake_no._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_no),
        ):
            entry_no = worker_main._fit_pytorch_tabm(
                x, y, device="cuda", seed=0, config={"epochs": 30, "patience": 3, "refit_full": False}
            )
        self.assertEqual(tr_no["net_builds"], 1)
        self.assertEqual(entry_no["metrics"]["refit_full"], 0.0)
        self.assertEqual(int(entry_no["metrics"]["n_train_final"]), n_tr)
        self.assertLess(float(np.max(np.abs(entry_no["mean"]))), 1.0)
        self.assertLess(float(abs(entry_no["y_mean"][0])), 1.0)

        # (c) NaN during Phase-2 refit -> cleanly falls back to Phase-1 best_state & Phase-1 scaler!
        fake_nan, tr_nan = _make_refit_fake_torch(val_losses=[0.9, 0.2, 0.3, 0.4, 0.5], refit_nan_epoch=2)

        def _build_nan(_inf: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            m = fake_nan._FakeModule(out_dim=out_d, k_ens=k_e)
            tr_nan["_active_net"] = m
            return m

        with (
            mock.patch.dict(sys.modules, fake_nan._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_nan),
        ):
            entry_nan = worker_main._fit_pytorch_tabm(
                x, y, device="cuda", seed=0, config={"epochs": 20, "patience": 3}
            )
        self.assertEqual(entry_nan["metrics"]["refit_full"], 0.0)
        self.assertEqual(int(entry_nan["metrics"]["n_train_final"]), n_tr)
        self.assertLess(float(np.max(np.abs(entry_nan["mean"]))), 1.0)
        self.assertEqual(float(entry_nan["net"].state_dict()["weight"].numpy()[0]), 2.0)

        # (d) Remaining max_seconds exhausted mid-refit -> falls back cleanly to Phase-1 best_state!
        fake_to, tr_to = _make_refit_fake_torch(val_losses=[0.9, 0.4, 0.2, 0.3, 0.4, 0.5])

        def _build_to(_inf: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            m = fake_to._FakeModule(out_dim=out_d, k_ens=k_e)
            tr_to["_active_net"] = m
            return m

        # Phase 1 takes 6 epochs (ticks <= 0.5s), Phase 2 hits budget on epoch 2 (> 1.0s)
        ticks = iter([100.0, 100.1, 100.2, 100.3, 100.4, 100.5, 100.6, 100.7, 100.8, 101.5, 102.0])
        with (
            mock.patch.dict(sys.modules, fake_to._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_to),
            mock.patch.object(worker_main.time, "monotonic", side_effect=lambda: next(ticks, 105.0)),
        ):
            entry_to = worker_main._fit_pytorch_tabm(
                x, y, device="cuda", seed=0, config={"epochs": 20, "patience": 3, "max_seconds": 1.0}
            )
        self.assertEqual(entry_to["metrics"]["refit_full"], 0.0)
        self.assertEqual(int(entry_to["metrics"]["n_train_final"]), n_tr)
        self.assertEqual(float(entry_to["net"].state_dict()["weight"].numpy()[0]), 3.0)

    # ------------------------------------------------------------------
    # 5. Standalone realmlp upgrade + in-template pytabkit CUDA/CPU verification
    # ------------------------------------------------------------------
    def test_07_standalone_realmlp_upgrade_and_pytabkit_no_silent_fallback(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.normal(size=(48, 5))
        y = 1.5 * x[:, 0] - 0.7 * x[:, 1] + 0.1 * rng.normal(size=48)

        # (a) Standalone realmlp passes proper multi-head ensemble defaults (NO k_ensemble=1 downgrade!)
        captured_cfgs: list[dict[str, Any]] = []

        class _StubTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def detach(self) -> _StubTensor:
                return self

            def cpu(self) -> _StubTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        class _StubNet:
            def state_dict(self) -> dict[str, Any]:
                return {"w": _StubTensor(np.ones((2, 1), dtype=np.float32))}

        def _capture_fit(x_in: np.ndarray, y_in: np.ndarray, *, device: str, seed: int, config: Any) -> dict[str, Any]:
            captured_cfgs.append(dict(config))
            return {
                "kind": "pytorch_tabm",
                "net": _StubNet(),
                "device": device,
                "med": np.zeros(x_in.shape[1]),
                "mean": np.zeros(x_in.shape[1]),
                "std": np.ones(x_in.shape[1]),
                "y_mean": np.zeros(1),
                "y_std": np.ones(1),
                "was_1d": True,
                "arch_cfg": {
                    "in_features": x_in.shape[1],
                    "out_dim": 1,
                    "k_ensemble": int(config["k_ensemble"]),
                    "hidden_dim": int(config["hidden_dim"]),
                    "n_blocks": int(config["n_blocks"]),
                },
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(worker_main, "_fit_pytorch_tabm", side_effect=_capture_fit),
        ):
            worker_main._save_standalone_artifact(
                "realmlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp),
                device="cuda",
                config={},
                seed=0,
            )
        self.assertEqual(len(captured_cfgs), 1)
        cfg_rm = captured_cfgs[0]
        self.assertEqual(cfg_rm["k_ensemble"], 4)
        self.assertGreaterEqual(cfg_rm["hidden_dim"], 192)
        self.assertGreaterEqual(cfg_rm["n_blocks"], 3)
        self.assertGreaterEqual(cfg_rm["epochs"], 100)
        self.assertTrue(cfg_rm["use_cosine_lr"])

        # (b) In-template fit_tabular("realmlp" | "tabm") with strict pytabkit on CUDA & CPU (zero silent fallback!)
        init_calls: list[dict[str, Any]] = []
        allowed_realmlp = {
            "device", "verbosity", "random_state", "n_threads", "n_epochs",
            "max_time", "lr", "wd", "hidden_sizes", "batch_size", "val_fraction",
        }
        allowed_tabm = {
            "device", "verbosity", "random_state", "n_threads", "n_epochs",
            "max_time", "lr", "weight_decay", "d_block", "n_blocks", "tabm_k",
            "batch_size", "patience", "val_fraction",
        }

        def _make_strict_reg(allowed_keys: set[str], *, fail_cuda: bool = False) -> type:
            class _StrictPyTabKitReg:
                def __init__(self, **kwargs: Any) -> None:
                    bad = set(kwargs) - allowed_keys
                    if bad:
                        raise ValueError(f"unexpected pytabkit kwargs: {sorted(bad)}")
                    self.kw = dict(kwargs)
                    init_calls.append(dict(kwargs))

                def fit(self, x_fit: np.ndarray, y_fit: np.ndarray) -> _StrictPyTabKitReg:
                    if fail_cuda and str(self.kw.get("device")) == "cuda":
                        raise RuntimeError("CUDA OOM simulated")
                    if not np.all(np.isfinite(x_fit)):
                        raise ValueError("Input X contains NaN or infinity")
                    self._coef = np.linalg.lstsq(x_fit, y_fit, rcond=None)[0]
                    return self

                def predict(self, x_pred: np.ndarray) -> np.ndarray:
                    if not np.all(np.isfinite(x_pred)):
                        raise ValueError("Input X contains NaN or infinity")
                    return x_pred @ self._coef

            return _StrictPyTabKitReg

        fake_ptk = types.ModuleType("pytabkit")
        fake_ptk.RealMLP_TD_Regressor = _make_strict_reg(allowed_realmlp)  # type: ignore[attr-defined]
        fake_ptk.TabM_D_Regressor = _make_strict_reg(allowed_tabm)  # type: ignore[attr-defined]

        # Dirty X with NaN & Inf + EcoGym-specific config keys (epochs, max_seconds, control_blind, hidden_dim)
        x_dirty = x.copy()
        x_dirty[0, 2] = np.nan
        x_dirty[1, 3] = np.inf
        ecogym_cfg = {"epochs": 25, "max_seconds": 12.0, "control_blind": True, "hidden_dim": 128, "patience": 10}

        with mock.patch.dict(sys.modules, {"pytabkit": fake_ptk}):
            for dev in ("cuda", "cpu"):
                entry_rm = worker_main._fit_tabular_estimator(
                    "realmlp", x_dirty, y, device=dev, config=ecogym_cfg, seed=0
                )
                self.assertEqual(entry_rm["backend"], f"pytabkit_realmlp:{dev}")
                self.assertEqual(entry_rm["kind"], "sk_multi")
                pred_rm = worker_main._predict_tabular_entry(entry_rm, x_dirty[:6])
                self.assertEqual(pred_rm.shape, (6,))
                self.assertTrue(np.all(np.isfinite(pred_rm)))

                entry_tm = worker_main._fit_tabular_estimator(
                    "tabm", x_dirty, y, device=dev, config={**ecogym_cfg, "k_ensemble": 6}, seed=0
                )
                self.assertEqual(entry_tm["backend"], f"pytabkit_tabm:{dev}")
                pred_tm = worker_main._predict_tabular_entry(entry_tm, x_dirty[:6])
                self.assertEqual(pred_tm.shape, (6,))
                self.assertTrue(np.all(np.isfinite(pred_tm)))

        # Verify CUDA error retries pytabkit on CPU cleanly instead of dropping pytabkit!
        fake_ptk_oom = types.ModuleType("pytabkit")
        fake_ptk_oom.RealMLP_TD_Regressor = _make_strict_reg(allowed_realmlp, fail_cuda=True)  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"pytabkit": fake_ptk_oom}):
            entry_cpu_retry = worker_main._fit_tabular_estimator(
                "realmlp", x_dirty, y, device="cuda", config={"epochs": 15}, seed=0
            )
            self.assertEqual(entry_cpu_retry["backend"], "pytabkit_realmlp:cpu")

    # ------------------------------------------------------------------
    # 6. Real PyTorch end-to-end test: 100% refit + SafeTensors tabular_features round-trip
    # ------------------------------------------------------------------
    @unittest.skipUnless(_HAS_TORCH, "real PyTorch not installed in this Python environment")
    def test_08_real_pytorch_tabm_100pct_refit_and_tabular_artifact_roundtrip(self) -> None:
        # Part A: Real PyTorch _fit_pytorch_tabm 100% refit on causal prefix
        rng = np.random.default_rng(101)
        n_rows = 160
        x = rng.normal(size=(n_rows, 6))
        y = 2.0 * x[:, 0] - 1.2 * x[:, 1] + 0.5 * x[:, 2] + 0.05 * rng.normal(size=n_rows)
        entry = worker_main._fit_pytorch_tabm(
            x,
            y,
            device="cpu",
            seed=0,
            config={
                "k_ensemble": 4,
                "hidden_dim": 64,
                "n_blocks": 2,
                "epochs": 25,
                "patience": 5,
                "use_cosine_lr": True,
            },
        )
        self.assertEqual(entry["metrics"]["refit_full"], 1.0)
        self.assertEqual(int(entry["metrics"]["n_train_final"]), n_rows)
        self.assertEqual(int(entry["metrics"]["refit_epochs_ran"]), int(entry["metrics"]["best_epoch"]))
        self.assertGreaterEqual(int(entry["metrics"]["best_epoch"]), 1)
        preds = worker_main._predict_tabular_entry(entry, x[-16:])
        self.assertEqual(preds.shape, (16,))
        self.assertTrue(np.all(np.isfinite(preds)))
        mae = float(np.mean(np.abs(preds - y[-16:])))
        self.assertLess(mae, 0.75, f"refitted TabM MAE unexpectedly high: {mae}")

        # Part B: Real PyTorch standalone 'realmlp' SafeTensors save -> _predict_from_artifact(history, future, spec)
        item = _make_multienv_prefix_item(
            task_id="pt_roundtrip", n_rows=64, n_targets=3, n_exog=8, n_env_fut=8, horizons=(1, 2), seed=9
        )
        x_tr, y_tr, fschema = tf.build_tabular_train_dataset([item])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = worker_main._save_standalone_artifact(
                "realmlp",
                "tabular_regressor",
                {"X_train": x_tr, "y_train": y_tr},
                root,
                device="cpu",
                config={"epochs": 8, "patience": 3, "hidden_dim": 64},
                seed=0,
            )
            # Verify realmlp default k_ensemble=4 & n_blocks=3 saved in safetensors arch_cfg!
            self.assertEqual(saved["config"]["arch_cfg"]["k_ensemble"], 4)
            self.assertEqual(saved["config"]["arch_cfg"]["n_blocks"], 3)
            self.assertEqual(saved["metrics"]["refit_full"], 1.0)
            self.assertEqual(int(saved["metrics"]["n_train_final"]), int(x_tr.shape[0]))

            manifest = {
                "kind": "tabular_regressor",
                "trainer": "realmlp",
                "config": saved["config"],
                "feature_schema": fschema,
            }
            cols = item["columns"]
            fcols = item["future_columns"]
            spec = item["spec"]
            hist_arr = item["values"][-30:].copy()
            hist_arr[:, 2] = 0.0  # y_2 constant zero
            fut_arr = item["fit_future"][-1]

            out_arrays, meta = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist_arr, "future": fut_arr},
                device="cpu",
                spec=spec,
                history_columns=cols,
                future_columns=fcols,
            )
            self.assertEqual(meta["output_kind"], "forecasts")
            fc_mat = out_arrays["forecasts"]
            self.assertEqual(fc_mat.shape, (3, 2))
            np.testing.assert_array_equal(fc_mat[2], [0.0, 0.0])
            for ti, t_name in enumerate(spec["targets"]):
                lo, hi = spec["bounds"][t_name]
                self.assertTrue(np.all(np.isfinite(fc_mat[ti])))
                self.assertTrue(np.all((fc_mat[ti] >= lo) & (fc_mat[ti] <= hi)))

            # Compare with legacy {'X_test': X} + reconstruct_tabular_forecasts -> bit-for-bit parity!
            x_feat, row_meta, meta_info = tf.featurize_tabular_inference(
                hist_arr, future=fut_arr, spec=spec, feature_schema=fschema,
                history_columns=cols, future_columns=fcols,
            )
            raw_out, raw_meta = worker_main._predict_from_artifact(
                Path(saved["weights_path"]), manifest, {"X_test": x_feat}, device="cpu"
            )
            self.assertEqual(raw_meta["output_kind"], "array")
            reconstructed = tf.reconstruct_tabular_forecast_array(
                raw_out["predictions"], row_meta, meta_info["targets"], meta_info["horizons"], spec=spec
            )
            np.testing.assert_allclose(fc_mat, reconstructed, rtol=0.0, atol=1e-12)

    @unittest.skipUnless(
        _HAS_HOST_ECOGYM and _safe_is_file(_PY310_TORCH_EXE),
        "requires host ecogym + py310 PyTorch environment for cross-venv broker round-trip",
    )
    def test_09_cross_venv_broker_real_pytorch_realmlp_roundtrip(self) -> None:
        """Full Python 3.12 host ModelBroker <-> Python 3.10 PyTorch 2.2.2 worker round-trip."""

        item = _make_multienv_prefix_item(
            task_id="xvenv_pt", n_rows=64, n_targets=3, n_exog=8, n_env_fut=8, horizons=(1, 2), seed=17
        )
        x_tr, y_tr, fschema = tf.build_tabular_train_dataset([item])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=store, python_executable=_PY310_TORCH_EXE
            )
            try:
                art = broker.train_standalone(
                    name="xvenv_realmlp_v2",
                    kind="tabular_regressor",
                    trainer="realmlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=fschema,
                    config={"epochs": 6, "patience": 3, "hidden_dim": 64},
                    train_tasks=["xvenv_pt"],
                    seed=0,
                )
                self.assertEqual(art["config"]["arch_cfg"]["k_ensemble"], 4)
                self.assertEqual(art["config"]["arch_cfg"]["n_blocks"], 3)
                self.assertEqual(art["metrics"]["refit_full"], 1.0)
                self.assertEqual(int(art["metrics"]["n_train_final"]), int(x_tr.shape[0]))

                cols = item["columns"]
                fcols = item["future_columns"]
                spec = item["spec"]
                hist_arr = item["values"][-30:].copy()
                hist_arr[:, 2] = 0.0
                fut_arr = item["fit_future"][-1]

                fc_out, _ = broker.predict_artifact(
                    art["digest"],
                    {"history_tail": hist_arr, "future": fut_arr},
                    spec=spec,
                    columns=cols,
                    future_columns=fcols,
                )
                self.assertIsInstance(fc_out, dict)
                assert isinstance(fc_out, dict)
                self.assertEqual(fc_out["y_2"], [0.0, 0.0])
                for t_name, vals_t in fc_out.items():
                    lo, hi = spec["bounds"][t_name]
                    self.assertTrue(all(math.isfinite(v) and lo <= v <= hi for v in vals_t))
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
