"""Regression tests for V20 Mode B model broker, client shim, and GPU worker fixes.

Covers:
1. [P0] Silent column-reordering corruption & int64 coercion on Track-2 ``sandbox_py``
   ``predict_artifact`` DataFrame / dict calls (``client_shim.py`` + ``broker.py``),
   while verifying built-in non-``sandbox_py`` predictors remain 100% unaffected.
2. [P0] PyTorch TabM & Torch Sequence GPU training bottlenecks (``worker_main.py``):
   - Adaptive CUDA/CPU batch sizing (TabM up to 512 on CUDA / 256 on CPU; Torch seq up to 256 on CUDA).
   - Strictly causal 15% tail validation holdout (zero scaler/label leakage) + early stopping
     (default patience=8) + best validation state restoration in ``_fit_pytorch_tabm``.
   - Elimination of per-batch ``loss.item()`` GPU-CPU synchronization in both ``_fit_pytorch_tabm``
     and ``_fit_torch_sequence``, with clean per-epoch NaN/Inf detection and time-budget stops.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import worker_main
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext

try:
    import pandas as pd  # type: ignore[import-not-found]

    _HAS_PANDAS = True
except Exception:
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False

try:
    import torch as _REAL_TORCH  # type: ignore[import-not-found]

    _HAS_TORCH = True
except Exception:
    _REAL_TORCH = None
    _HAS_TORCH = False


class _MiniDataFrame:
    """Minimal pandas-compatible DataFrame stub so tests run without pandas installed."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data: dict[str, list[Any]] = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, cols: Any) -> Any:
        if isinstance(cols, (list, tuple)):
            return _MiniDataFrame({c: self._data[c] for c in cols})
        return np.asarray(self._data[cols])

    def select_dtypes(self, include: Any = None) -> _MiniDataFrame:
        keep: dict[str, list[Any]] = {}
        for col, vals in self._data.items():
            if not vals or all(isinstance(v, (int, float, bool, np.number, np.bool_)) for v in vals):
                keep[col] = vals
        return _MiniDataFrame(keep)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        cols = [np.asarray(self._data[c], dtype=dtype) for c in self.columns]
        arr = np.column_stack(cols)
        return arr.copy() if copy else arr


def _make_df(data: dict[str, Any]) -> Any:
    return pd.DataFrame(data) if _HAS_PANDAS else _MiniDataFrame(data)


def _load_installed_shim(tmp_dir: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(tmp_dir)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_torch(
    *,
    device_type: str = "cuda",
    tabm_val_losses: list[float] | None = None,
    tabm_train_nan_epoch: int | None = None,
    seq_val_losses: list[float] | None = None,
    seq_train_nan_epoch: int | None = None,
    forbid_item_in_batch: bool = True,
) -> tuple[types.ModuleType, dict[str, Any]]:
    """Build a self-contained deterministic fake ``torch`` module that instruments batch sizes and ``.item()`` syncs."""

    tracker: dict[str, Any] = {
        "batch_sizes": [],
        "in_batch_phase": False,
        "epoch_n_train": 0,
        "epoch_seen_rows": 0,
        "item_calls_total": 0,
        "item_calls_in_batch": 0,
        "train_epochs_started": 0,
        "val_calls": 0,
        "loaded_state": None,
        "final_weight": None,
        "saved_states": [],
    }

    class _FakeDevice:
        def __init__(self, spec_str: Any) -> None:
            s = str(spec_str).lower()
            self.type = "cuda" if s.startswith("cuda") else ("mps" if s.startswith("mps") else s.split(":")[0])
            self._spec = s

        def __str__(self) -> str:
            return self._spec

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, *, device: Any = None, is_loss: bool = False, is_train_batch: bool = False):
            raw = np.asarray(arr)
            self._arr = raw if np.issubdtype(raw.dtype, np.integer) else np.asarray(raw, dtype=np.float32)
            self.device = device or _FakeDevice(device_type)
            self.requires_grad = False
            self._is_loss = is_loss
            self._is_train_batch = is_train_batch

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def size(self, dim: int | None = None) -> Any:
            return self._arr.shape if dim is None else self._arr.shape[dim]

        def __len__(self) -> int:
            return int(self._arr.shape[0])

        def __getitem__(self, idx: Any) -> _FakeTensor:
            if isinstance(idx, _FakeTensor):
                sel = self._arr[idx._arr]
                return _FakeTensor(sel, device=self.device)
            return _FakeTensor(self._arr[idx], device=self.device)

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

        def requires_grad_(self, flag: bool = True) -> _FakeTensor:
            self.requires_grad = bool(flag)
            return self

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=dim), device=self.device)

        def expand(self, *sizes: int) -> _FakeTensor:
            target = tuple(self._arr.shape[i] if s == -1 else s for i, s in enumerate(sizes))
            return _FakeTensor(np.broadcast_to(self._arr, target).copy(), device=self.device)

        def expand_as(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.broadcast_to(self._arr, other.shape).copy(), device=self.device)

        def mean(self, dim: int | None = None) -> _FakeTensor:
            val = np.mean(self._arr, axis=dim)
            return _FakeTensor(np.asarray(val, dtype=np.float32), device=self.device)

        def new_tensor(self, val: Any) -> _FakeTensor:
            return _FakeTensor(np.asarray(val, dtype=np.float32), device=self.device)

        def backward(self) -> None:
            return None

        def item(self) -> float:
            tracker["item_calls_total"] += 1
            if tracker["in_batch_phase"]:
                tracker["item_calls_in_batch"] += 1
                if forbid_item_in_batch:
                    raise AssertionError("forbidden per-batch .item() GPU-CPU synchronization detected")
            return float(np.asarray(self._arr).reshape(-1)[0])

        def _binop(self, other: Any, fn: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else np.asarray(other, dtype=np.float32)
            return _FakeTensor(fn(self._arr, rhs), device=self.device)

        def __add__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: a + b)

        def __radd__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: b + a)

        def __sub__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: a - b)

        def __mul__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: a * b)

        def __rmul__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: b * a)

        def __truediv__(self, other: Any) -> _FakeTensor:
            return self._binop(other, lambda a, b: a / b)

    class _FakeModule:
        def __init__(self, out_dim: int = 1, k_ens: int = 1, n_horizons: int = 1) -> None:
            self._training = True
            self._out_dim = out_dim
            self._k_ens = k_ens
            self._n_horizons = n_horizons
            self._epoch = -1
            self._batches_seen_this_epoch = 0
            self._expected_batches_per_epoch = 0
            self._w = _FakeTensor(np.array([0.0], dtype=np.float32))
            self.control_head_active = True

        def to(self, dev: Any) -> _FakeModule:
            self._w = self._w.to(dev)
            return self

        def train(self) -> _FakeModule:
            self._training = True
            self._epoch += 1
            self._batches_seen_this_epoch = 0
            tracker["epoch_seen_rows"] = 0
            tracker["train_epochs_started"] += 1
            return self

        def eval(self) -> _FakeModule:
            self._training = False
            tracker["in_batch_phase"] = False
            return self

        def parameters(self) -> list[_FakeTensor]:
            return [self._w]

        def named_parameters(self) -> list[tuple[str, _FakeTensor]]:
            return [("weight", self._w)]

        def state_dict(self) -> dict[str, _FakeTensor]:
            return {"weight": self._w.clone()}

        def load_state_dict(self, state: dict[str, _FakeTensor], strict: bool = True) -> None:
            self._w = state["weight"].clone()
            tracker["loaded_state"] = float(self._w._arr[0])

        def __call__(self, *args: _FakeTensor) -> _FakeTensor:
            x = args[0]
            if self._training:
                bs = int(x.shape[0])
                tracker["batch_sizes"].append(bs)
                self._batches_seen_this_epoch += 1
                tracker["epoch_seen_rows"] += bs
                # Stay in batch phase while inside mini-batch loop (exited once all rows of epoch processed)
                if tracker["epoch_n_train"] > 0:
                    tracker["in_batch_phase"] = tracker["epoch_seen_rows"] < tracker["epoch_n_train"]
                else:
                    tracker["in_batch_phase"] = self._batches_seen_this_epoch < self._expected_batches_per_epoch
                self._w = _FakeTensor(np.array([float(self._epoch) + 1.0], dtype=np.float32), device=x.device)
                tracker["final_weight"] = float(self._w._arr[0])
                if self._k_ens > 1:
                    is_nan = tabm_train_nan_epoch is not None and self._epoch == tabm_train_nan_epoch
                    val = float("nan") if is_nan else (1.0 / (self._epoch + 2.0))
                    out = np.full((bs, self._k_ens, self._out_dim), val, dtype=np.float32)
                    return _FakeTensor(out, device=x.device)
                is_nan = seq_train_nan_epoch is not None and self._epoch == seq_train_nan_epoch
                val = float("nan") if is_nan else (1.0 / (self._epoch + 2.0))
                out = np.full((bs, self._n_horizons, self._out_dim), val, dtype=np.float32)
                return _FakeTensor(out, device=x.device)
            # eval mode
            tracker["val_calls"] += 1
            n = int(x.shape[0])
            if self._k_ens > 1:
                idx = min(self._epoch, len(tabm_val_losses) - 1) if tabm_val_losses else 0
                target_val = tabm_val_losses[idx] if tabm_val_losses else 0.1
                out = np.full((n, self._k_ens, self._out_dim), target_val, dtype=np.float32)
                return _FakeTensor(out, device=x.device)
            idx = min(self._epoch, len(seq_val_losses) - 1) if seq_val_losses else 0
            target_val = seq_val_losses[idx] if seq_val_losses else 0.1
            out = np.full((n, self._n_horizons, self._out_dim), target_val, dtype=np.float32)
            return _FakeTensor(out, device=x.device)

    class _FakeSmoothL1:
        def __init__(self, beta: float = 0.5) -> None:
            self.beta = beta

        def __call__(self, pred: _FakeTensor, tgt: _FakeTensor) -> _FakeTensor:
            # In eval mode with scripted tabm_val_losses, return the scripted scalar directly.
            if tabm_val_losses is not None and pred.ndim == 2:
                val = float(pred._arr.reshape(-1)[0])
                return _FakeTensor(np.array(val, dtype=np.float32), device=pred.device, is_loss=True)
            val = float(np.mean(np.abs(pred._arr - tgt._arr))) if np.isfinite(pred._arr).all() else float("nan")
            return _FakeTensor(np.array(val, dtype=np.float32), device=pred.device, is_loss=True)

    class _FakeOpt:
        def __init__(self, params: Any, lr: float = 1e-3, weight_decay: float = 0.0) -> None:
            self.params = params
            self.lr = lr

        def zero_grad(self, set_to_none: bool = True) -> None:
            return None

        def step(self) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn_utils = types.ModuleType("torch.nn.utils")
    fake_optim = types.ModuleType("torch.optim")
    fake_cuda = types.ModuleType("torch.cuda")

    def _fake_randperm(n: int, device: Any = None) -> _FakeTensor:
        tracker["epoch_n_train"] = int(n)
        tracker["epoch_seen_rows"] = 0
        return _FakeTensor(np.arange(int(n), dtype=np.int64), device=device)

    def _fake_tensor(arr: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
        return _FakeTensor(np.asarray(arr, dtype=dtype or np.float32), device=device)

    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.device = _FakeDevice  # type: ignore[attr-defined]
    fake_torch.tensor = _fake_tensor  # type: ignore[attr-defined]
    fake_torch.randperm = _fake_randperm  # type: ignore[attr-defined]
    fake_torch.mean = lambda t: _FakeTensor(np.asarray(np.mean(t._arr), dtype=np.float32), device=t.device)  # type: ignore[attr-defined]
    fake_torch.relu = lambda t: _FakeTensor(np.maximum(t._arr, 0.0), device=t.device)  # type: ignore[attr-defined]
    fake_torch.stack = lambda seq: _FakeTensor(np.stack([s._arr for s in seq]), device=seq[0].device)  # type: ignore[attr-defined]
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _s: None  # type: ignore[attr-defined]
    fake_cuda.is_available = lambda: device_type == "cuda"  # type: ignore[attr-defined]
    fake_cuda.manual_seed_all = lambda _s: None  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    fake_nn.Module = _FakeModule  # type: ignore[attr-defined]
    fake_nn.SmoothL1Loss = _FakeSmoothL1  # type: ignore[attr-defined]
    fake_nn_utils.clip_grad_norm_ = lambda _params, _max_norm: 0.0  # type: ignore[attr-defined]
    fake_nn.utils = fake_nn_utils  # type: ignore[attr-defined]
    fake_optim.AdamW = _FakeOpt  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]
    fake_torch.optim = fake_optim  # type: ignore[attr-defined]
    fake_torch._FakeModule = _FakeModule  # type: ignore[attr-defined]
    fake_torch._FakeTensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch._fake_submodules = {  # type: ignore[attr-defined]
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.utils": fake_nn_utils,
        "torch.optim": fake_optim,
        "torch.cuda": fake_cuda,
    }
    return fake_torch, tracker


class V20ModelsFixesTests(unittest.TestCase):
    """Comprehensive regression tests for V20 broker/shim/worker root-cause fixes."""

    # ------------------------------------------------------------------
    # Fix 1 [P0]: sandbox_py column order + int64 preservation
    # ------------------------------------------------------------------
    def test_01_sandbox_py_non_leading_targets_dataframe_preserves_spec_order_and_int64(self) -> None:
        """End-to-end HTTP shim -> broker -> sandboxed model_def.py with targets at [0, 4, 2]."""

        # 6 columns with targets at indices [0, 4, 2] (non-leading targets!)
        col_names = ["y_a", "exog_1", "y_c", "exog_2", "y_b", "exog_3"]
        spec: dict[str, Any] = {
            "targets": ["y_a", "y_b", "y_c"],
            "horizons": [1, 2],
            "step": "1h",
            "season_steps": 24,
            "columns": [
                {"name": "y_a", "role": "target"},
                {"name": "exog_1", "role": "exogenous"},
                {"name": "y_c", "role": "target"},
                {"name": "exog_2", "role": "exogenous"},
                {"name": "y_b", "role": "target"},
                {"name": "exog_3", "role": "action"},
            ],
            "known_future_columns": ["exog_3"],
        }

        n = 12
        rows = np.arange(n, dtype=np.float64)
        # Distinct 100-separated sentinel bases per column so any column permutation fails loudly!
        col_data = {
            "y_a": 100.0 + rows,
            "exog_1": 200.0 + rows,
            "y_c": 300.0 + rows,
            "exog_2": 400.0 + rows,
            "y_b": 500.0 + rows,
            "exog_3": 600.0 + rows,
        }
        hist_df = _make_df(col_data)
        fut_df = _make_df({"exog_3": [1.5, 2.5]})

        # Track-2 model_def.py using the exact documented spec["columns"] indexing contract
        model_def_src = """
import numpy as np

def predict(weights_path, arrays, manifest, spec):
    assert isinstance(spec, dict), f"missing spec: {spec!r}"
    cols = [c["name"] if isinstance(c, dict) else str(c) for c in spec["columns"]]
    cidx = {name: i for i, name in enumerate(cols)}
    assert "values" in arrays, f"missing values key in {sorted(arrays.keys())}"
    assert "history_tail" in arrays, f"missing history_tail key in {sorted(arrays.keys())}"
    vals = np.asarray(arrays["values"])
    tail = np.asarray(arrays["history_tail"])
    assert vals.shape == tail.shape and vals.shape[1] == len(cols), f"shape mismatch {vals.shape} vs {tail.shape}"
    assert np.allclose(vals, tail), "values and history_tail diverged"
    if "_history_columns" in spec:
        assert list(spec["_history_columns"]) == cols, f"_history_columns={spec['_history_columns']} != {cols}"
    assert "time" in arrays, f"missing time key in {sorted(arrays.keys())}"
    t_arr = arrays["time"]
    assert t_arr.dtype == np.int64, f"time dtype corrupted: {t_arr.dtype}"
    assert t_arr.shape == (vals.shape[0],), f"time shape corrupted: {t_arr.shape}"
    assert "history_len" in arrays, f"missing history_len key in {sorted(arrays.keys())}"
    hl_arr = arrays["history_len"]
    assert hl_arr.dtype == np.int64, f"history_len dtype corrupted: {hl_arr.dtype}"
    hl_val = int(hl_arr.reshape(-1)[0])
    if hl_val != vals.shape[0]:
        assert int(t_arr[-1]) == (1 << 58) + 13, f"int64 precision lost: {t_arr[-1]}"
        assert hl_val == 987654321012345, f"history_len value corrupted: {hl_arr}"
    else:
        assert int(t_arr[-1]) == vals.shape[0] - 1, f"auto time corrupted: {t_arr[-1]}"
    if "well_idx" in arrays:
        wi = arrays["well_idx"]
        assert wi.dtype == np.int64, f"integer metadata well_idx dtype corrupted: {wi.dtype}"
    if "segment_id" in arrays:
        sg = arrays["segment_id"]
        assert sg.dtype == np.int64, f"segment_id dtype corrupted: {sg.dtype}"
    fut = arrays.get("future")
    f0 = float(fut[0, 0]) if fut is not None else 0.0
    f1 = float(fut[1, 0]) if fut is not None and fut.shape[0] > 1 else f0
    # Return values indexed strictly via spec["columns"]: h=1 from arrays["values"], h=2 from arrays["history_tail"]
    out = {}
    for tgt in spec["targets"]:
        ci = cidx[tgt]
        out[tgt] = [
            float(vals[-1, ci]) + f0,
            float(tail[-1, ci]) + f1,
        ]
    return out
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            art = store.save(
                name="sandbox_non_leading_targets",
                kind="sequence_custom",
                trainer="custom:test_non_leading.py",
                weights={"dummy": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["task_non_leading"],
            )
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                cancel = threading.Event()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True),
                    cache=broker.cache,
                    artifacts=store,
                    broker=broker,
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx, cancel=cancel)
                env = {
                    broker_mod.BROKER_URL_ENV: sess["url"],
                    broker_mod.BROKER_TOKEN_ENV: sess["token"],
                    shim_mod.JUDGE_RPC_ENV: "0",
                }
                client = _load_installed_shim(root / "ep", "_test_v20_shim_sandbox_py")
                expected = {
                    "y_a": [111.0 + 1.5, 111.0 + 2.5],
                    "y_b": [511.0 + 1.5, 511.0 + 2.5],
                    "y_c": [311.0 + 1.5, 311.0 + 2.5],
                }
                big_base = (1 << 58) + 13 - (n - 1)
                time_i64 = np.arange(big_base, big_base + n, dtype=np.int64)
                hist_len_i64 = np.array([987654321012345], dtype=np.int64)
                well_i64 = np.arange(n, dtype=np.int32)
                seg_i64 = np.zeros(n, dtype=np.int64)

                with mock.patch.dict(os.environ, env, clear=False):
                    # (a) Bare DataFrame call: client.predict_artifact(digest, history_df, future=..., spec=spec)
                    fc_df = client.predict_artifact(art["digest"], hist_df, future=fut_df, spec=spec)
                    self.assertEqual(fc_df, expected)

                    # (b) Explicit dict with DataFrame history_tail/values + int64 metadata arrays
                    fc_dict_df = client.predict_artifact(
                        art["digest"],
                        {
                            "history_tail": hist_df,
                            "values": hist_df,
                            "time": time_i64,
                            "history_len": hist_len_i64,
                            "well_idx": well_i64,
                            "segment_id": seg_i64,
                            "future": fut_df,
                        },
                        spec=spec,
                    )
                    self.assertEqual(fc_dict_df, expected)

                    # (c) Explicit dict with DataFrame history_tail + raw ndarray values + Python int lists
                    fc_mixed = client.predict_artifact(
                        art["digest"],
                        {
                            "history_tail": hist_df,
                            "values": hist_df.to_numpy(dtype=np.float64),
                            "time": time_i64.tolist(),
                            "history_len": [987654321012345],
                            "future": fut_df,
                        },
                        spec=spec,
                    )
                    self.assertEqual(fc_mixed, expected)

                    # (d) Permuted DataFrame with an extra non-numeric timestamp column -> aligned to spec["columns"]
                    permuted_df = _make_df({
                        "timestamp": [f"2026-01-01T{i:02d}:00Z" for i in range(n)],
                        "exog_3": col_data["exog_3"],
                        "y_b": col_data["y_b"],
                        "exog_2": col_data["exog_2"],
                        "y_c": col_data["y_c"],
                        "exog_1": col_data["exog_1"],
                        "y_a": col_data["y_a"],
                    })
                    fc_perm = client.predict_artifact(art["digest"], permuted_df, future=fut_df, spec=spec)
                    self.assertEqual(fc_perm, expected)

                # (e) Judge reverse-RPC path (both inline JSON and .npz IPC) preserves column order and int64!
                ipc_dir = root / "judge_ipc"
                ipc_dir.mkdir()
                fake_rpc = types.SimpleNamespace(
                    call=lambda method, wire_payload: broker.handle_judge_call(
                        method,
                        wire_payload,
                        session_id="judge_sess_v20",
                        ipc_dir=ipc_dir,
                        stage="validation",
                        columns=col_names,
                        fit_time=time_i64,
                        fit_values=hist_df.to_numpy(dtype=np.float64),
                        stage_time=time_i64,
                        stage_values=hist_df.to_numpy(dtype=np.float64),
                        step="1h",
                        spec=spec,
                        position=n,
                        context=ctx,
                    )
                )
                judge_env = {
                    shim_mod.JUDGE_RPC_ENV: "1",
                    shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir),
                }
                with (
                    mock.patch.dict(os.environ, judge_env, clear=False),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}),
                ):
                    fc_judge = client.predict_artifact(
                        art["digest"],
                        {
                            "history_tail": hist_df,
                            "values": hist_df,
                            "time": time_i64,
                            "history_len": hist_len_i64,
                            "well_idx": well_i64,
                            "segment_id": seg_i64,
                            "future": fut_df,
                        },
                        spec=spec,
                    )
                    self.assertEqual(fc_judge, expected)
            finally:
                broker.close()

    def test_02_inline_and_broker_int64_preservation_and_fractional_float_safety(self) -> None:
        """Verify int64 preservation across shim inline JSON & broker coercion without corrupting fractional floats."""

        with tempfile.TemporaryDirectory() as tmp:
            client = _load_installed_shim(Path(tmp), "_test_v20_shim_int64")

        big_time = np.array([(1 << 58) + 1, (1 << 58) + 2, (1 << 58) + 3], dtype=np.int64)
        hist_len = np.array([123456], dtype=np.int64)
        frac_time = np.array([0.5, 1.5, 2.5], dtype=np.float64)

        # Client-side _to_artifact_array
        t_out = client._to_artifact_array("time", big_time)
        self.assertEqual(t_out.dtype, np.int64)
        np.testing.assert_array_equal(t_out, big_time)

        hl_out = client._to_artifact_array("history_len", [123456])
        self.assertEqual(hl_out.dtype, np.int64)
        np.testing.assert_array_equal(hl_out, hist_len)

        frac_out = client._to_artifact_array("time", frac_time)
        self.assertEqual(frac_out.dtype, np.float64)
        np.testing.assert_allclose(frac_out, frac_time)

        # Inline JSON round-trip (judge RPC fast path)
        inline = client._try_encode_inline_arrays({"time": t_out, "history_len": hl_out})
        self.assertIsNotNone(inline)
        decoded = broker_mod._decode_inline_arrays(inline)
        self.assertEqual(decoded["time"].dtype, np.int64)
        self.assertEqual(decoded["history_len"].dtype, np.int64)
        np.testing.assert_array_equal(decoded["time"], big_time)
        np.testing.assert_array_equal(decoded["history_len"], hist_len)

        # Broker-side coercion helper
        self.assertEqual(broker_mod._coerce_artifact_array("time", big_time, preserve_int=True).dtype, np.int64)
        self.assertEqual(broker_mod._coerce_artifact_array("history_len", [42], preserve_int=True).dtype, np.int64)
        self.assertEqual(
            broker_mod._coerce_artifact_array("well_id", np.array([1, 2], dtype=np.int32), preserve_int=True).dtype,
            np.int64,
        )
        self.assertEqual(
            broker_mod._coerce_artifact_array("X_test", [[1, 2]], preserve_int=True).dtype,
            np.float64,
        )
        self.assertEqual(
            broker_mod._coerce_artifact_array("time", frac_time, preserve_int=True).dtype,
            np.float64,
        )

    def test_03_builtin_non_sandbox_py_predictors_remain_unaffected(self) -> None:
        """Built-in sequence artifacts still receive targets-first column alignment regardless of DataFrame order."""

        t = np.arange(48, dtype=np.float64)
        y_a = 10.0 + 0.3 * np.sin(t / 4.0) + 0.02 * t
        y_b = 50.0 + 0.5 * np.cos(t / 5.0) - 0.01 * t
        y_c = 100.0 + 0.8 * np.sin(t / 3.0)
        ex1 = 500.0 + 3.0 * np.cos(t / 6.0)
        ex2 = 700.0 + 2.0 * np.sin(t / 7.0)
        u1 = np.sin(t / 5.0)
        # Built-in sequence trainer expects targets leading: [y_a, y_b, y_c, ex1, ex2]
        hist_train = np.column_stack([y_a, y_b, y_c, ex1, ex2])
        fut_train = u1[:, None]
        spec = {
            "targets": ["y_a", "y_b", "y_c"],
            "horizons": [1, 2],
            "known_future_columns": ["u1"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                manifest = broker.train_standalone(
                    name="builtin_non_leading_check",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": hist_train, "future": fut_train, "spec": spec},
                    config={"lookback": 8},
                    train_tasks=["task_builtin"],
                    device="cpu",
                    seed=0,
                )
                digest = manifest["digest"]

                cancel = threading.Event()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                    cache=broker.cache,
                    artifacts=store,
                    broker=broker,
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx, cancel=cancel)
                env = {
                    broker_mod.BROKER_URL_ENV: sess["url"],
                    broker_mod.BROKER_TOKEN_ENV: sess["token"],
                    shim_mod.JUDGE_RPC_ENV: "0",
                }
                client = _load_installed_shim(root / "ep", "_test_v20_shim_builtin")

                # Non-leading target DataFrame (targets at [0, 4, 2] after dropping non-numeric timestamp)
                df_non_leading = _make_df({
                    "timestamp": [f"t{i}" for i in range(16)],
                    "y_a": y_a[-16:],
                    "ex1": ex1[-16:],
                    "y_c": y_c[-16:],
                    "ex2": ex2[-16:],
                    "y_b": y_b[-16:],
                })
                fut_df = _make_df({"u1": [0.25, 0.75]})

                # Reference prediction directly via targets-first ndarray
                ref_fc, _ = broker.predict_artifact(
                    digest,
                    {"history_tail": hist_train[-16:], "future": np.array([[0.25], [0.75]], dtype=np.float64)},
                    spec=spec,
                )

                with mock.patch.dict(os.environ, env, clear=False):
                    fc_with_spec = client.predict_artifact(digest, df_non_leading, future=fut_df, spec=spec)
                    fc_no_spec = client.predict_artifact(digest, df_non_leading, future=fut_df)
                    fc_dict_tail = client.predict_artifact(
                        digest, {"history_tail": df_non_leading, "future": fut_df}, spec=spec
                    )

                for tgt in ("y_a", "y_b", "y_c"):
                    np.testing.assert_allclose(fc_with_spec[tgt], ref_fc[tgt], rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(fc_no_spec[tgt], ref_fc[tgt], rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(fc_dict_tail[tgt], ref_fc[tgt], rtol=0.0, atol=1e-12)

                # Non-artifact client_shim helpers (e.g. _to_numeric_matrix) still default to targets-first!
                mat_aligned, cols_aligned = client._to_numeric_matrix_with_cols(df_non_leading, spec)
                self.assertEqual(cols_aligned, ["y_a", "y_b", "y_c", "ex1", "ex2"])
                np.testing.assert_allclose(mat_aligned, hist_train[-16:], rtol=0.0, atol=1e-12)
            finally:
                broker.close()

    def test_04_sandbox_py_cache_separates_history_columns_when_spec_none(self) -> None:
        """LRU cache key includes history_columns so spec=None calls with distinct column orders never collide."""

        model_def_src = """
import numpy as np

def predict(weights_path, arrays, manifest, spec):
    cols = list((spec or {}).get("_history_columns") or [])
    vals = np.asarray(arrays["values"], dtype=np.float64)
    idx = cols.index("y_target")
    return {"y_target": [float(vals[-1, idx])]}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            art = store.save(
                name="sandbox_cols_cache_test",
                kind="sequence_custom",
                trainer="custom:cols_cache.py",
                weights={"w": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["t1"],
            )
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                raw = np.array([[10.0, 999.0], [20.0, 888.0]], dtype=np.float64)
                out1, hit1 = broker.predict_artifact(
                    art["digest"], {"payload": raw}, columns=["y_target", "exog"], spec=None
                )
                self.assertFalse(hit1)
                self.assertEqual(out1, {"y_target": [20.0]})

                # Same numeric array, swapped column metadata -> MUST cache-miss and read col 1!
                out2, hit2 = broker.predict_artifact(
                    art["digest"], {"payload": raw}, columns=["exog", "y_target"], spec=None
                )
                self.assertFalse(hit2)
                self.assertEqual(out2, {"y_target": [888.0]})

                # Repeating first call hits LRU cache
                out1_again, hit1_again = broker.predict_artifact(
                    art["digest"], {"payload": raw}, columns=["y_target", "exog"], spec=None
                )
                self.assertTrue(hit1_again)
                self.assertEqual(out1_again, out1)
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # Fix 2 [P0]: PyTorch TabM & Torch Sequence GPU training fixes
    # ------------------------------------------------------------------
    def test_05_adaptive_batch_size_helpers_cuda_cpu_and_overrides(self) -> None:
        """Verify adaptive batch sizing formulas for both TabM and Torch Sequence trainers."""

        # TabM CUDA: min(512, max(64, n_train // 16)) clamped to [1, n_train]
        self.assertEqual(worker_main._resolve_tabm_batch_size(16, "cuda", {}), 16)
        self.assertEqual(worker_main._resolve_tabm_batch_size(100, "cuda", {}), 64)
        self.assertEqual(worker_main._resolve_tabm_batch_size(2048, "cuda", {}), 128)
        self.assertEqual(worker_main._resolve_tabm_batch_size(4096, "cuda", {}), 256)
        self.assertEqual(worker_main._resolve_tabm_batch_size(10000, "cuda", {}), 512)
        self.assertEqual(worker_main._resolve_tabm_batch_size(25000, "cuda", {}), 512)

        # TabM CPU: min(256, max(64, n_train // 16)) clamped to [1, n_train]
        self.assertEqual(worker_main._resolve_tabm_batch_size(16, "cpu", {}), 16)
        self.assertEqual(worker_main._resolve_tabm_batch_size(100, "cpu", {}), 64)
        self.assertEqual(worker_main._resolve_tabm_batch_size(2048, "cpu", {}), 128)
        self.assertEqual(worker_main._resolve_tabm_batch_size(10000, "cpu", {}), 256)

        # Torch Sequence CUDA: min(256, max(64, n_train // 16)) clamped to [1, n_train]
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(20, "cuda", {}), 20)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(100, "cuda", {}), 64)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(2048, "cuda", {}), 128)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(8000, "cuda", {}), 256)

        # Torch Sequence CPU: min(128, max(32, n_train // 16)) clamped to [1, n_train]
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(12, "cpu", {}), 12)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(100, "cpu", {}), 32)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(4000, "cpu", {}), 128)

        # Explicit batch_size override is honored and clamped to n_train
        self.assertEqual(worker_main._resolve_tabm_batch_size(1000, "cuda", {"batch_size": 192}), 192)
        self.assertEqual(worker_main._resolve_tabm_batch_size(50, "cuda", {"batch_size": 192}), 50)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(1000, "cuda", {"batch_size": 96}), 96)

    def test_06_pytorch_tabm_causal_split_early_stopping_best_state_and_cuda_batch_size(self) -> None:
        """TabM uses adaptive CUDA bs, strictly causal 15% tail val (zero leakage), early stopping, and best state."""

        n_rows = 4000
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(n_rows, 4))
        y = rng.normal(0.0, 1.0, size=(n_rows,))
        # Inject massive sentinel shift into the final 15% validation tail (600 rows):
        # a leaky scaler fitted on all rows would shift med/mean/std/y_mean/y_std massively!
        n_val = round(n_rows * 0.15)
        n_tr = n_rows - n_val  # 3400 -> CUDA bs = min(512, max(64, 3400 // 16)) = 212
        x[n_tr:] += 1e6
        y[n_tr:] += 1e6

        # Script validation losses: improves ep 0 -> 1 -> 2 (best at ep 2, weight=3.0), then worsens for patience=4
        val_losses = [0.8, 0.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        fake_torch, tracker = _make_fake_torch(
            device_type="cuda",
            tabm_val_losses=val_losses,
            forbid_item_in_batch=True,
        )
        expected_bs = min(512, max(64, n_tr // 16))
        expected_batches = math.ceil(n_tr / expected_bs)

        def _fake_build_net(in_f: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            mod = fake_torch._FakeModule(out_dim=out_d, k_ens=k_e)
            mod._expected_batches_per_epoch = expected_batches
            return mod

        with (
            mock.patch.dict(sys.modules, fake_torch._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_fake_build_net),
        ):
            entry = worker_main._fit_pytorch_tabm(
                x, y, device="cuda", seed=0, config={"epochs": 40, "patience": 4, "refit_full": False}
            )

        # 1. Strictly causal scaler & target stats: computed ONLY on x[:n_tr], y[:n_tr]
        self.assertLess(float(np.max(np.abs(entry["mean"]))), 1.0)
        self.assertLess(float(np.max(np.abs(entry["med"]))), 1.0)
        self.assertLess(float(np.max(np.abs(entry["std"] - 1.0))), 0.2)
        self.assertLess(float(abs(entry["y_mean"][0])), 1.0)
        self.assertLess(float(abs(entry["y_std"][0] - 1.0)), 0.2)

        # 2. Adaptive CUDA batch size used (212, NOT 64!)
        self.assertEqual(int(entry["metrics"]["batch_size"]), expected_bs)
        self.assertEqual(int(entry["metrics"]["n_train"]), n_tr)
        self.assertEqual(int(entry["metrics"]["n_val"]), n_val)
        self.assertGreater(expected_bs, 64)
        self.assertEqual(max(tracker["batch_sizes"]), expected_bs)

        # 3. Early stopping triggered at epoch 7 (ep 2 best + 4 bad epochs ep 3,4,5,6 -> 7 epochs total << 40)
        self.assertEqual(int(entry["metrics"]["epochs_ran"]), 7)
        self.assertAlmostEqual(entry["metrics"]["val_loss"], 0.2, places=6)

        # 4. Best validation state dict (epoch 2 -> weight=3.0) restored, NOT final overfit epoch 6 (weight=7.0)
        self.assertEqual(tracker["loaded_state"], 3.0)
        self.assertEqual(tracker["final_weight"], 7.0)
        self.assertEqual(float(entry["net"].state_dict()["weight"].numpy()[0]), 3.0)

        # 5. Zero per-batch .item() syncs! Exactly 2 .item() calls per epoch (1 train + 1 val)
        self.assertEqual(tracker["item_calls_in_batch"], 0)
        self.assertEqual(tracker["item_calls_total"], 7 * 2)

    def test_07_pytorch_tabm_small_dataset_nan_guard_and_time_budget(self) -> None:
        """TabM skips val holdout for n_rows < 40, breaks cleanly on NaN restoring best state, and honors budget."""

        rng = np.random.default_rng(11)
        # (a) Small dataset (n_rows=24 < 40) -> no validation holdout
        x_small = rng.normal(size=(24, 3))
        y_small = rng.normal(size=(24,))
        fake_torch_s, _ = _make_fake_torch(device_type="cpu")

        def _build_small(in_f: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            mod = fake_torch_s._FakeModule(out_dim=out_d, k_ens=k_e)
            mod._expected_batches_per_epoch = 1
            return mod

        with (
            mock.patch.dict(sys.modules, fake_torch_s._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_small),
        ):
            entry_s = worker_main._fit_pytorch_tabm(x_small, y_small, device="cpu", seed=0, config={"epochs": 5})
        self.assertEqual(int(entry_s["metrics"]["n_train"]), 24)
        self.assertEqual(int(entry_s["metrics"]["n_val"]), 0)
        self.assertEqual(int(entry_s["metrics"]["epochs_ran"]), 5)
        self.assertNotIn("val_loss", entry_s["metrics"])

        # (b) NaN train loss on epoch 3 -> breaks cleanly and restores epoch-1 best state!
        x_nan = rng.normal(size=(200, 3))
        y_nan = rng.normal(size=(200,))
        fake_torch_n, tracker_n = _make_fake_torch(
            device_type="cuda",
            tabm_val_losses=[0.5, 0.25, 0.30, 0.99],
            tabm_train_nan_epoch=3,
        )

        def _build_nan(in_f: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            mod = fake_torch_n._FakeModule(out_dim=out_d, k_ens=k_e)
            mod._expected_batches_per_epoch = math.ceil(170 / 64)
            return mod

        with (
            mock.patch.dict(sys.modules, fake_torch_n._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_nan),
        ):
            entry_n = worker_main._fit_pytorch_tabm(
                x_nan, y_nan, device="cuda", seed=0, config={"epochs": 20, "patience": 8}
            )
        self.assertEqual(int(entry_n["metrics"]["epochs_ran"]), 4)
        self.assertEqual(tracker_n["loaded_state"], 2.0)  # ep 1 best state restored!
        self.assertTrue(math.isfinite(entry_n["metrics"]["train_loss"]))

        # (c) Time budget max_seconds exits cleanly after 2 epochs and restores best state
        fake_torch_t, tracker_t = _make_fake_torch(device_type="cuda", tabm_val_losses=[0.9, 0.4, 0.3, 0.2])

        def _build_t(in_f: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            mod = fake_torch_t._FakeModule(out_dim=out_d, k_ens=k_e)
            mod._expected_batches_per_epoch = math.ceil(170 / 64)
            return mod

        mono_vals = iter([100.0, 100.2, 101.5, 102.0])
        with (
            mock.patch.dict(sys.modules, fake_torch_t._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_t),
            mock.patch.object(worker_main.time, "monotonic", side_effect=lambda: next(mono_vals, 105.0)),
        ):
            entry_t = worker_main._fit_pytorch_tabm(
                x_nan, y_nan, device="cuda", seed=0, config={"epochs": 50, "max_seconds": 1.0}
            )
        self.assertEqual(int(entry_t["metrics"]["epochs_ran"]), 2)
        self.assertEqual(tracker_t["loaded_state"], 2.0)

        # (d) Large dataset with n_val > 2048 exercises chunked validation evaluation cleanly
        x_big = rng.normal(size=(16000, 3))
        y_big = rng.normal(size=(16000,))
        fake_torch_b, tracker_b = _make_fake_torch(device_type="cuda", tabm_val_losses=[0.6, 0.3, 0.4, 0.5])

        def _build_b(in_f: int, out_d: int, k_e: int, _h: int, _b: int) -> Any:
            return fake_torch_b._FakeModule(out_dim=out_d, k_ens=k_e)

        with (
            mock.patch.dict(sys.modules, fake_torch_b._fake_submodules),
            mock.patch.object(worker_main, "_build_pytorch_tabm_net", side_effect=_build_b),
        ):
            entry_b = worker_main._fit_pytorch_tabm(
                x_big, y_big, device="cuda", seed=0, config={"epochs": 10, "patience": 2}
            )
        self.assertEqual(int(entry_b["metrics"]["batch_size"]), 512)
        self.assertEqual(int(entry_b["metrics"]["n_val"]), 2400)
        self.assertEqual(int(entry_b["metrics"]["epochs_ran"]), 4)
        self.assertAlmostEqual(entry_b["metrics"]["val_loss"], 0.3, places=6)
        self.assertEqual(tracker_b["loaded_state"], 2.0)
        self.assertEqual(tracker_b["item_calls_in_batch"], 0)
        # Phase 1: 4 epochs * 2 (train+val) + Phase 2 refit_full=True: best_epoch=2 epochs * 1 (train only, 0 per-batch)
        self.assertEqual(tracker_b["item_calls_total"], 4 * 2 + 2)

    def test_08_torch_sequence_adaptive_cuda_bs_zero_per_batch_item_sync_and_nan_guard(self) -> None:
        """Torch sequence uses adaptive CUDA bs (up to 256), zero per-batch .item() syncs, and NaN/early-stop guards."""

        n_rows = 4600
        rng = np.random.default_rng(19)
        hist = np.column_stack([
            10.0 + np.cumsum(rng.normal(0.0, 0.1, size=n_rows)),
            rng.normal(0.0, 1.0, size=n_rows),
        ])
        spec = {"targets": ["y0"], "horizons": [1, 2], "step": "1h", "season_steps": 24}

        fake_torch, tracker = _make_fake_torch(
            device_type="cuda",
            seq_val_losses=[0.5, 0.4, 0.3, 0.35, 0.4],
            forbid_item_in_batch=True,
        )

        def _fake_build_seq(arch: str, seq_len: int, n_t: int, n_e: int, n_h: int, cfg: Any, **_kw: Any) -> Any:
            return fake_torch._FakeModule(out_dim=n_t, k_ens=1, n_horizons=n_h)

        with (
            mock.patch.dict(sys.modules, fake_torch._fake_submodules),
            mock.patch.object(worker_main, "_build_torch_sequence_net", side_effect=_fake_build_seq),
        ):
            entry = worker_main._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                device="cuda",
                config={"lookback": 8, "epochs": 5, "early_stopping": False},
                seed=0,
            )

        n_win = int(entry["metrics"]["n_windows"])
        expected_bs = min(256, max(64, n_win // 16))
        expected_batches_per_ep = math.ceil(n_win / expected_bs)
        self.assertGreater(expected_bs, 64)
        self.assertEqual(expected_bs, 256)
        self.assertEqual(int(entry["metrics"]["batch_size"]), expected_bs)
        self.assertEqual(int(entry["metrics"]["epochs_ran"]), 5)
        self.assertEqual(max(tracker["batch_sizes"]), expected_bs)
        self.assertEqual(len(tracker["batch_sizes"]), 5 * expected_batches_per_ep)
        # ZERO .item() calls inside the inner mini-batch loop — exactly 1 .item() call per epoch!
        self.assertEqual(tracker["item_calls_in_batch"], 0)
        self.assertEqual(tracker["item_calls_total"], 5)

        # Now verify NaN loss on epoch 2 breaks cleanly without crashing!
        fake_torch_nan, tracker_nan = _make_fake_torch(
            device_type="cuda",
            seq_train_nan_epoch=2,
            forbid_item_in_batch=True,
        )

        def _fake_build_seq_nan(arch: str, seq_len: int, n_t: int, n_e: int, n_h: int, cfg: Any, **_kw: Any) -> Any:
            return fake_torch_nan._FakeModule(out_dim=n_t, k_ens=1, n_horizons=n_h)

        with (
            mock.patch.dict(sys.modules, fake_torch_nan._fake_submodules),
            mock.patch.object(worker_main, "_build_torch_sequence_net", side_effect=_fake_build_seq_nan),
        ):
            entry_nan = worker_main._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                device="cuda",
                config={"lookback": 8, "epochs": 10, "early_stopping": False},
                seed=0,
            )
        self.assertEqual(int(entry_nan["metrics"]["epochs_ran"]), 3)
        self.assertEqual(tracker_nan["item_calls_in_batch"], 0)
        self.assertTrue(math.isfinite(entry_nan["metrics"]["train_mse"]))

        # Verify early-stopping path on _fit_sequence_estimator also has 0 per-batch syncs and restores best state!
        fake_torch_es, tracker_es = _make_fake_torch(
            device_type="cuda",
            seq_val_losses=[0.9, 0.2, 0.5, 0.6, 0.7, 0.8],
            forbid_item_in_batch=True,
        )

        def _fake_build_seq_es(arch: str, seq_len: int, n_t: int, n_e: int, n_h: int, cfg: Any, **_kw: Any) -> Any:
            return fake_torch_es._FakeModule(out_dim=n_t, k_ens=1, n_horizons=n_h)

        # Make yv_f zeros so _norm_mse(val_pred, yv_f, yv_s) reflects seq_val_losses monotonically!
        hist_es = np.zeros((4600, 2), dtype=np.float64)
        hist_es[:, 0] = np.sin(np.arange(4600) / 20.0) * 1e-4
        with (
            mock.patch.dict(sys.modules, fake_torch_es._fake_submodules),
            mock.patch.object(worker_main, "_build_torch_sequence_net", side_effect=_fake_build_seq_es),
        ):
            entry_es = worker_main._fit_sequence_estimator(
                "dlinear_revin",
                hist_es,
                spec,
                device="cuda",
                config={"lookback": 8, "epochs": 20, "patience": 4, "early_stopping": True},
                seed=0,
            )
        self.assertEqual(int(entry_es["metrics"]["epochs_ran"]), 6)
        self.assertEqual(tracker_es["loaded_state"], 2.0)
        self.assertEqual(tracker_es["item_calls_in_batch"], 0)
        self.assertEqual(tracker_es["item_calls_total"], 6 * 2)

    def test_09_static_ast_invariant_no_item_sync_inside_minibatch_loops(self) -> None:
        """Static guard: neither TabM nor torch sequence calls .item() inside a mini-batch for-loop."""

        for fn in (worker_main._fit_pytorch_tabm, worker_main._fit_sequence_estimator):
            src = inspect.getsource(fn)
            tree = ast.parse(src)
            batch_loops: list[ast.For] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "s":
                    batch_loops.append(node)
            self.assertGreaterEqual(len(batch_loops), 1, f"{fn.__name__} missing expected mini-batch loop")
            for loop in batch_loops:
                for inner in ast.walk(loop):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                        self.assertNotEqual(
                            inner.func.attr,
                            "item",
                            f"{fn.__name__} must not call .item() inside mini-batch loop (forces GPU-CPU sync)",
                        )

    @unittest.skipUnless(_HAS_TORCH, "real PyTorch not installed in local unit-test venv")
    def test_10_real_pytorch_tabm_and_sequence_smoke(self) -> None:
        """Real PyTorch end-to-end smoke test (runs automatically whenever torch is installed)."""

        rng = np.random.default_rng(42)
        x = rng.normal(size=(120, 4))
        y = 2.0 * x[:, 0] - 0.5 * x[:, 1] + 0.1 * rng.normal(size=120)
        entry = worker_main._fit_pytorch_tabm(x, y, device="cpu", seed=0, config={"epochs": 12, "patience": 4})
        self.assertEqual(int(entry["metrics"]["n_val"]), 18)
        self.assertEqual(int(entry["metrics"]["n_train"]), 102)
        pred = worker_main._predict_tabular_entry(entry, x[:10])
        self.assertEqual(pred.shape, (10,))
        self.assertTrue(np.all(np.isfinite(pred)))

        t = np.arange(80, dtype=np.float64)
        hist = np.column_stack([np.sin(t / 5.0), np.cos(t / 5.0)])
        seq_entry = worker_main._fit_sequence_estimator(
            "dlinear_revin",
            hist,
            {"targets": ["y0"], "horizons": [1, 2], "step": "1h", "season_steps": 12},
            device="cpu",
            config={"lookback": 8, "epochs": 8},
            seed=0,
        )
        fc = worker_main._predict_sequence_entry(seq_entry, hist[-16:])
        self.assertEqual(fc.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(fc)))


    def test_11_resolve_max_seconds_fallback_and_validation(self) -> None:
        self.assertIsNone(worker_main._resolve_max_seconds({}))
        self.assertEqual(worker_main._resolve_max_seconds({"max_seconds": 12.5, "time_budget_seconds": 30.0}), 12.5)
        self.assertEqual(worker_main._resolve_max_seconds({"max_seconds": None, "time_budget_seconds": 30.0}), 30.0)
        self.assertIsNone(worker_main._resolve_max_seconds({"max_seconds": True, "time_budget_seconds": False}))
        self.assertIsNone(worker_main._resolve_max_seconds({"max_seconds": float("inf")}))
        self.assertIsNone(worker_main._resolve_max_seconds({"max_seconds": float("nan")}))
        self.assertIsNone(worker_main._resolve_max_seconds({"max_seconds": -5.0, "time_budget_seconds": "bad"}))

    def test_12_batch_size_bool_val_fraction_and_two_stage_early_stage1_exit(self) -> None:
        # Bool batch_size must be ignored (not coerced to 1)
        self.assertEqual(worker_main._resolve_tabm_batch_size(2048, "cuda", {"batch_size": True}), 128)
        self.assertEqual(worker_main._resolve_torch_seq_batch_size(2048, "cuda", {"batch_size": True}), 128)
        # val_fraction handles None / bool / NaN / Inf / bounds cleanly
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": None}), 0.15)
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": True}), 0.15)
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": float("nan")}), 0.15)
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": float("inf")}), 0.15)
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": 0.9}), 0.4)
        self.assertAlmostEqual(worker_main._resolve_val_fraction({"val_fraction": 0.01}), 0.05)

        # Two-stage sequence training interrupted during Stage 1 (max_seconds expires at ep=0 < stage1_epochs)
        # must keep control_head_active=False, zero fut_scale/fut_linear, and report stage2_ran=0.0.
        n_rows = 80
        rng = np.random.default_rng(7)
        hist = np.column_stack([
            10.0 + np.cumsum(rng.normal(0.0, 0.1, size=n_rows)),
            rng.normal(0.0, 1.0, size=n_rows),
        ])
        fut = rng.normal(0.0, 1.0, size=(n_rows, 2, 1))
        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "step": "1h",
            "season_steps": 12,
            "known_future_columns": ["act_u"],
            "future_columns": [{"name": "act_u", "role": "action"}],
        }
        fake_torch, _tracker = _make_fake_torch(device_type="cpu")

        class _Zeroable:
            def __init__(self, val: float = 0.1) -> None:
                self.val = val
                self.zeroed = False

            def zero_(self) -> None:
                self.val = 0.0
                self.zeroed = True

        class _TwoStageFakeNet(fake_torch._FakeModule):
            def __init__(self, out_dim: int, n_horizons: int) -> None:
                super().__init__(out_dim=out_dim, k_ens=1, n_horizons=n_horizons)
                self.control_head_active = True
                self._has_monotonicity = False
                self.fut_scale = _Zeroable(0.1)
                self.fut_linear = types.SimpleNamespace(weight=_Zeroable(0.5))

            def named_parameters(self):
                return [("base.w", self._w), ("fut_scale", self._w)]

        built_nets: list[Any] = []

        def _build_two_stage(arch: str, seq_len: int, n_t: int, n_e: int, n_h: int, cfg: Any, **_kw: Any) -> Any:
            m = _TwoStageFakeNet(out_dim=n_t, n_horizons=n_h)
            built_nets.append(m)
            return m

        # Force monotonic clock to exceed max_seconds right after epoch 0 (stage1_epochs = round(0.3*10) = 3)
        ticks = iter([100.0, 200.0, 200.0, 200.0])
        with (
            mock.patch.dict(sys.modules, fake_torch._fake_submodules),
            mock.patch.object(worker_main, "_build_torch_sequence_net", side_effect=_build_two_stage),
            mock.patch.object(worker_main, "_wrap_torch_future_net", side_effect=lambda base, *_a, **_kw: base),
            mock.patch.object(worker_main.time, "monotonic", side_effect=lambda: next(ticks, 200.0)),
        ):
            entry = worker_main._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                future=fut,
                future_columns=["act_u"],
                device="cpu",
                config={
                    "lookback": 6,
                    "epochs": 10,
                    "max_seconds": 1.0,
                    "two_stage_orthogonal": True,
                    "early_stopping": False,
                },
                seed=0,
            )
        self.assertEqual(len(built_nets), 1)
        net = built_nets[0]
        self.assertEqual(int(entry["metrics"]["epochs_ran"]), 1)
        self.assertEqual(entry["metrics"].get("stage2_ran"), 0.0)
        self.assertFalse(net.control_head_active)
        self.assertTrue(net.fut_scale.zeroed)
        self.assertTrue(net.fut_linear.weight.zeroed)

        # When Stage 2 IS entered, control_head_active stays True and fut_scale is NOT zeroed
        built_nets.clear()
        with (
            mock.patch.dict(sys.modules, fake_torch._fake_submodules),
            mock.patch.object(worker_main, "_build_torch_sequence_net", side_effect=_build_two_stage),
            mock.patch.object(worker_main, "_wrap_torch_future_net", side_effect=lambda base, *_a, **_kw: base),
        ):
            entry_ok = worker_main._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                future=fut,
                future_columns=["act_u"],
                device="cpu",
                config={
                    "lookback": 6,
                    "epochs": 6,
                    "two_stage_orthogonal": True,
                    "early_stopping": False,
                },
                seed=0,
            )
        self.assertEqual(len(built_nets), 1)
        self.assertEqual(entry_ok["metrics"].get("stage2_ran"), 1.0)
        self.assertTrue(built_nets[0].control_head_active)
        self.assertFalse(built_nets[0].fut_scale.zeroed)


if __name__ == "__main__":
    unittest.main()
