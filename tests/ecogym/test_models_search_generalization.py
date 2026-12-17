"""Generalization tests for Mode B model runtime (broker, worker_main) and structured registry search."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.episodes import search as search_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import worker_main as wm
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import ModelBroker, _select_tsfm_covariates
from ecogym.episodes.models.cache import ModelCache


def _make_mock_torch_modules() -> tuple[types.ModuleType, types.ModuleType]:
    """Minimal NumPy-backed mock of ``torch`` and ``torch.nn`` to verify RevIN & future-net math without PyTorch."""

    class _Tensor:
        def __init__(self, data: object, dtype: object = np.float32) -> None:
            if isinstance(data, _Tensor):
                arr = np.array(data.arr, dtype=dtype if dtype is not None else data.arr.dtype, copy=True)
            else:
                arr = np.asarray(data, dtype=dtype if dtype is not None else np.float32)
            self.arr = arr
            self.device = "cpu"
            self.dtype = arr.dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        def copy(self) -> _Tensor:
            return _Tensor(self.arr.copy(), dtype=self.arr.dtype)

        def clone(self) -> _Tensor:
            return self.copy()

        def detach(self) -> _Tensor:
            return self

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def to(self, *args: object, **kwargs: object) -> _Tensor:
            dt = kwargs.get("dtype", self.arr.dtype)
            return _Tensor(self.arr, dtype=dt)

        def reshape(self, *shape: int) -> _Tensor:
            return _Tensor(self.arr.reshape(*shape), dtype=self.arr.dtype)

        def mean(self, dim: int | None = None, keepdim: bool = False) -> _Tensor:
            return _Tensor(np.mean(self.arr, axis=dim, keepdims=keepdim), dtype=self.arr.dtype)

        def var(self, dim: int | None = None, keepdim: bool = False, unbiased: bool = True) -> _Tensor:
            ddof = 1 if unbiased else 0
            return _Tensor(np.var(self.arr, axis=dim, keepdims=keepdim, ddof=ddof), dtype=self.arr.dtype)

        def abs(self) -> _Tensor:
            return _Tensor(np.abs(self.arr), dtype=self.arr.dtype)

        def clamp_min(self, lo: float) -> _Tensor:
            return _Tensor(np.maximum(self.arr, lo), dtype=self.arr.dtype)

        def expand_as(self, other: _Tensor) -> _Tensor:
            return _Tensor(np.broadcast_to(self.arr, other.shape).copy(), dtype=self.arr.dtype)

        def repeat(self, *reps: int) -> _Tensor:
            return _Tensor(np.tile(self.arr, reps), dtype=self.arr.dtype)

        def transpose(self, dim0: int, dim1: int) -> _Tensor:
            axes = list(range(self.arr.ndim))
            axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
            return _Tensor(np.transpose(self.arr, axes), dtype=self.arr.dtype)

        def zero_(self) -> _Tensor:
            self.arr.fill(0.0)
            return self

        def __getitem__(self, key: object) -> _Tensor:
            return _Tensor(self.arr[key], dtype=self.arr.dtype)

        def _val(self, other: object) -> np.ndarray | float:
            return other.arr if isinstance(other, _Tensor) else other  # type: ignore[return-value]

        def __add__(self, other: object) -> _Tensor:
            return _Tensor(self.arr + self._val(other), dtype=self.arr.dtype)

        def __radd__(self, other: object) -> _Tensor:
            return _Tensor(self._val(other) + self.arr, dtype=self.arr.dtype)

        def __sub__(self, other: object) -> _Tensor:
            return _Tensor(self.arr - self._val(other), dtype=self.arr.dtype)

        def __rsub__(self, other: object) -> _Tensor:
            return _Tensor(self._val(other) - self.arr, dtype=self.arr.dtype)

        def __mul__(self, other: object) -> _Tensor:
            return _Tensor(self.arr * self._val(other), dtype=self.arr.dtype)

        def __rmul__(self, other: object) -> _Tensor:
            return _Tensor(self._val(other) * self.arr, dtype=self.arr.dtype)

        def __truediv__(self, other: object) -> _Tensor:
            return _Tensor(self.arr / self._val(other), dtype=self.arr.dtype)

    class _Parameter(_Tensor):
        pass

    class _Module:
        def __init__(self) -> None:
            self._buffers: dict[str, _Tensor] = {}
            self._persistent_buffers: set[str] = set()

        def register_buffer(self, name: str, tensor: _Tensor, persistent: bool = True) -> None:
            self._buffers[name] = tensor
            if persistent:
                self._persistent_buffers.add(name)
            setattr(self, name, tensor)

        def __call__(self, *args: object, **kwargs: object) -> object:
            return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

        def to(self, *_args: object, **_kwargs: object) -> _Module:
            return self

        def eval(self) -> _Module:
            return self

        def named_parameters(self, prefix: str = "") -> list[tuple[str, _Parameter]]:
            out: list[tuple[str, _Parameter]] = []
            for k, v in self.__dict__.items():
                if k.startswith("_"):
                    continue
                full = f"{prefix}{k}"
                if isinstance(v, _Parameter):
                    out.append((full, v))
                elif isinstance(v, _Module):
                    out.extend(v.named_parameters(f"{full}."))
                elif isinstance(v, _ModuleList):
                    for idx, m in enumerate(v):
                        out.extend(m.named_parameters(f"{full}.{idx}."))
            return out

        def state_dict(self, prefix: str = "") -> dict[str, _Tensor]:
            out: dict[str, _Tensor] = {}
            for k, v in self.__dict__.items():
                if k.startswith("_"):
                    continue
                full = f"{prefix}{k}"
                if isinstance(v, _Parameter):
                    out[full] = v
                elif k in self._buffers:
                    if k in self._persistent_buffers:
                        out[full] = v
                elif isinstance(v, _Module):
                    out.update(v.state_dict(f"{full}."))
                elif isinstance(v, _ModuleList):
                    for idx, m in enumerate(v):
                        out.update(m.state_dict(f"{full}.{idx}."))
            return out

        def load_state_dict(self, state: dict[str, _Tensor], strict: bool = True) -> None:
            sd = self.state_dict()
            missing = set(sd.keys()) - set(state.keys())
            unexpected = set(state.keys()) - set(sd.keys())
            if strict and (missing or unexpected):
                raise RuntimeError(f"strict load mismatch: missing={missing}, unexpected={unexpected}")
            for k, v in state.items():
                if k in sd:
                    sd[k].arr[...] = v.arr

    class _ModuleList(list):
        pass

    class _Linear(_Module):
        def __init__(self, in_f: int, out_f: int, bias: bool = True) -> None:
            super().__init__()
            rng = np.random.default_rng(in_f * 31 + out_f)
            self.weight = _Parameter(rng.normal(0.0, 0.2, size=(out_f, in_f)).astype(np.float32))
            self.bias = _Parameter(np.zeros((out_f,), dtype=np.float32)) if bias else None

        def forward(self, x: _Tensor) -> _Tensor:
            out = x.arr @ self.weight.arr.T
            if self.bias is not None:
                out = out + self.bias.arr
            return _Tensor(out, dtype=np.float32)

    class _SiLU(_Module):
        def forward(self, x: _Tensor) -> _Tensor:
            sig = 1.0 / (1.0 + np.exp(-np.clip(x.arr, -20.0, 20.0)))
            return _Tensor(x.arr * sig, dtype=np.float32)

    class _Sequential(_Module):
        def __init__(self, *layers: _Module) -> None:
            super().__init__()
            for idx, layer in enumerate(layers):
                setattr(self, str(idx), layer)
            self._layers = layers

        def forward(self, x: _Tensor) -> _Tensor:
            cur = x
            for layer in self._layers:
                cur = layer(cur)  # type: ignore[assignment]
            return cur

    class _AvgPool1d(_Module):
        def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
            super().__init__()
            self.k = int(kernel_size)

        def forward(self, x: _Tensor) -> _Tensor:
            b, c, length = x.shape
            out_len = length - self.k + 1
            out = np.empty((b, c, out_len), dtype=np.float32)
            for i in range(out_len):
                out[:, :, i] = np.mean(x.arr[:, :, i : i + self.k], axis=2)
            return _Tensor(out, dtype=np.float32)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _Module  # type: ignore[attr-defined]
    nn_mod.Parameter = _Parameter  # type: ignore[attr-defined]
    nn_mod.ModuleList = _ModuleList  # type: ignore[attr-defined]
    nn_mod.Linear = _Linear  # type: ignore[attr-defined]
    nn_mod.SiLU = _SiLU  # type: ignore[attr-defined]
    nn_mod.Sequential = _Sequential  # type: ignore[attr-defined]
    nn_mod.AvgPool1d = _AvgPool1d  # type: ignore[attr-defined]
    nn_mod.init = types.SimpleNamespace(zeros_=lambda t: t.zero_())  # type: ignore[attr-defined]

    torch_mod = types.ModuleType("torch")
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.float32 = np.float32  # type: ignore[attr-defined]
    torch_mod.ones = lambda *shape, dtype=np.float32: _Tensor(np.ones(shape, dtype=dtype), dtype=dtype)  # type: ignore[attr-defined]
    torch_mod.zeros = lambda *shape, dtype=np.float32: _Tensor(np.zeros(shape, dtype=dtype), dtype=dtype)  # type: ignore[attr-defined]
    torch_mod.full = lambda shape, val, dtype=np.float32: _Tensor(np.full(shape, val, dtype=dtype), dtype=dtype)  # type: ignore[attr-defined]
    torch_mod.tensor = lambda data, dtype=np.float32, device=None: _Tensor(data, dtype=dtype)  # type: ignore[attr-defined]
    torch_mod.from_numpy = lambda arr: _Tensor(arr, dtype=arr.dtype)  # type: ignore[attr-defined]
    torch_mod.sqrt = lambda x: _Tensor(np.sqrt(x.arr), dtype=x.arr.dtype)  # type: ignore[attr-defined]
    torch_mod.maximum = lambda a, b: _Tensor(np.maximum(a.arr, b.arr), dtype=a.arr.dtype)  # type: ignore[attr-defined]
    torch_mod.cat = lambda seq, dim=0: _Tensor(np.concatenate([t.arr for t in seq], axis=dim), dtype=seq[0].arr.dtype)  # type: ignore[attr-defined]
    torch_mod.stack = lambda seq, dim=0: _Tensor(np.stack([t.arr for t in seq], axis=dim), dtype=seq[0].arr.dtype)  # type: ignore[attr-defined]
    torch_mod.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    torch_mod.device = lambda d: str(d)  # type: ignore[attr-defined]

    return torch_mod, nn_mod


class BrokerRoleNormalizationTests(unittest.TestCase):
    def test_select_tsfm_covariates_recognizes_all_canonical_v2_roles(self) -> None:
        rng = np.random.default_rng(123)
        n = 80
        base_sig = np.sin(np.linspace(0.0, 6.0, n))
        # Target y + 5 covariates with identical correlation to y, differing ONLY in declared role.
        # Non-predictive roles ("calendar", "audit", "other") must lose tie-breaks to canonical
        # predictive v2 roles ("action", "weather_forecast", "environment", "community_state").
        y = base_sig + 0.05 * rng.normal(size=n)
        cov_shared = base_sig + 0.4 * rng.normal(size=n)
        # Build uncorrelated perturbations with exact equal abs-correlation to y by duplicating cov_shared
        # with distinct orthogonal noise components so dedup (>0.985) does not drop them.
        cols_data = [y]
        for _ in range(7):
            ortho = rng.normal(size=n)
            ortho -= (np.dot(ortho, base_sig) / np.dot(base_sig, base_sig)) * base_sig
            ortho = ortho / (np.std(ortho) + 1e-12)
            # Match correlation across all 7 covariates tightly (~0.70) while keeping pairwise corr < 0.85
            cols_data.append(0.7 * (cov_shared - np.mean(cov_shared)) / np.std(cov_shared) + 0.7 * ortho)
        fit_vals = np.column_stack(cols_data)
        col_names = [
            "y_target",
            "cal_hour_sin",
            "audit_marker",
            "meta_misc",
            "u_act",
            "nwp_fc",
            "env_ctrl",
            "comm_st",
        ]
        # Force identical correlations for cols 1..7 by using exact same correlation structure per test case:
        # Compare 1 calendar col vs 1 v2-role col with IDENTICAL values (different column positions).
        for v2_role in ("action", "weather_forecast", "environment", "community_state", "outside_weather", "actuator"):
            pair_vals = np.column_stack([y, cov_shared, cov_shared.copy()])
            # Perturb column 2 slightly less than 0.01 correlation lower so ONLY the +0.02 role bonus makes it win!
            pair_vals[:, 2] = cov_shared + 0.03 * rng.normal(size=n)
            pair_spec = {
                "targets": ["y_target"],
                "columns": [
                    {"name": "y_target", "role": "state"},
                    {"name": "cal_col", "role": "calendar"},
                    {"name": "v2_col", "role": v2_role},
                ],
            }
            live = np.ones(3, dtype=np.int32)
            sel = _select_tsfm_covariates(
                pair_vals,
                1,
                live,
                max_covariates=1,
                columns=["y_target", "cal_col", "v2_col"],
                spec=pair_spec,
            )
            self.assertIsNotNone(sel)
            assert sel is not None
            self.assertEqual(
                int(sel[0, 0]),
                2,
                msg=f"v2 role {v2_role!r} failed to receive canonical role bonus over calendar",
            )

        # Verify known_future_specs role fallback also grants bonus when columns omits the role.
        pair_vals2 = np.column_stack([y, cov_shared, cov_shared + 0.02 * rng.normal(size=n)])
        sel_kf = _select_tsfm_covariates(
            pair_vals2,
            1,
            np.ones(3, dtype=np.int32),
            max_covariates=1,
            columns=["y_target", "audit_col", "kf_act"],
            spec={
                "targets": ["y_target"],
                "columns": [{"name": "y_target", "role": "target"}, {"name": "audit_col", "role": "audit"}],
                "known_future_specs": [{"name": "kf_act", "role": "action"}],
            },
        )
        assert sel_kf is not None
        self.assertEqual(int(sel_kf[0, 0]), 2)
        self.assertEqual(broker_mod.canonical_role("weather_forecast"), "forecast")
        self.assertEqual(broker_mod.canonical_role("community_state"), "state")
        self.assertEqual(broker_mod.canonical_role("action"), "action")
        self.assertEqual(broker_mod.canonical_role("environment"), "environment")
        self.assertEqual(len(col_names), fit_vals.shape[1])


class WorkerMainGeneralizationTests(unittest.TestCase):
    def test_structural_zero_clamp_and_hardcoded_domain_lists_removed(self) -> None:
        self.assertFalse(hasattr(wm, "_structural_zero_clamp_mask"))
        self.assertFalse(hasattr(wm, "_ACTION_FUTURE_TOKENS"))
        self.assertFalse(hasattr(wm, "_ACTION_ROLE_TOKENS"))
        self.assertFalse(hasattr(wm, "_detect_series_runs"))
        self.assertFalse(hasattr(wm, "_slice_episodic_history_tail"))

    def test_action_future_col_indices_uses_canonical_role_not_domain_tokens(self) -> None:
        # Obfuscated column names MUST be resolved strictly via canonical_role(role) == "action".
        fut_cols = ["f_alpha_9", "f_beta_2", "f_gamma_7", "f_delta_4"]
        fut_specs = [
            {"name": "f_alpha_9", "role": "weather_forecast"},
            {"name": "f_beta_2", "role": "action"},
            {"name": "f_gamma_7", "role": "environment"},
            {"name": "f_delta_4", "role": "actuator"},
        ]
        self.assertEqual(
            wm._action_future_col_indices(fut_cols, len(fut_cols), future_specs=fut_specs),
            [1, 3],
        )

        # When future_specs declares ZERO action columns, domain-looking names MUST NOT trigger fallback guessing!
        domain_cols = ["pump_rate", "valve_open", "inflow_dose", "release_pulse"]
        non_action_specs = [{"name": c, "role": "environment"} for c in domain_cols]
        self.assertEqual(
            wm._action_future_col_indices(domain_cols, len(domain_cols), future_specs=non_action_specs),
            [],
        )

        # When future_specs is absent, domain words like pump/valve/inflow/dose are NOT matched,
        # while generic canonical role tokens (action/control/setpoint) still match cleanly.
        self.assertEqual(wm._action_future_col_indices(domain_cols, len(domain_cols)), [])
        self.assertEqual(
            wm._action_future_col_indices(["env_temp", "action_u0", "control_sp"], 3),
            [1, 2],
        )

    def test_revin_and_future_net_strict_affine_and_zero_crossing_invariance(self) -> None:
        torch_mod, nn_mod = _make_mock_torch_modules()
        with patch.dict(sys.modules, {"torch": torch_mod, "torch.nn": nn_mod}):
            rng = np.random.default_rng(7)
            y_base = rng.normal(loc=2.5, scale=1.5, size=(3, 12, 2)).astype(np.float32)
            # Make batch element 1 a constant zero-variance (day-1 padded) window to stress the scale floor!
            y_base[1, :, 0] = 3.0
            y_base[1, :, 1] = 0.0
            base_train_std = np.array([1.8, 0.7], dtype=np.float64)
            fut_w = torch_mod.tensor(rng.normal(size=(3, 2, 3)).astype(np.float32))

            def _run_forward(y_np: np.ndarray, t_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                base_net = wm._build_torch_sequence_net(
                    "dlinear_revin",
                    seq_len=12,
                    n_targets=2,
                    n_exog=0,
                    n_horizons=2,
                    cfg={"predict_residuals": True, "kernel_size": 5},
                    train_target_std=t_std,
                )
                wrapped = wm._wrap_torch_future_net(
                    base_net, n_targets=2, n_fut=3, cfg={"future_hidden_dim": 16}, train_target_std=t_std
                )
                # Give fut_linear non-zero weights so the linear skip path scale floor is tested!
                wrapped.fut_linear.weight.arr[...] = np.array(
                    [[0.3, -0.2, 0.1, 0.05, 0.4, -0.15], [-0.25, 0.35, 0.2, -0.1, 0.15, 0.05]],
                    dtype=np.float32,
                )
                yt = torch_mod.tensor(y_np)
                base_out = base_net(yt).numpy().copy()
                full_out = wrapped(yt, None, fut_w).numpy().copy()
                return base_out, full_out

            base_ref, full_ref = _run_forward(y_base, base_train_std)

            # Test strict affine equivariance across huge scale+shift, tiny scale, and zero-crossing shift!
            transforms = [
                (1000.0, 5000.0),
                (1e-4, 0.0),
                (1.0, -50.0),
                (0.01, -2.5),
            ]
            for a, b in transforms:
                y_tr = (a * y_base + b).astype(np.float32)
                tstd_tr = a * base_train_std
                base_tr, full_tr = _run_forward(y_tr, tstd_tr)
                # Residual predictions must scale strictly by `a` and be invariant to `b`!
                np.testing.assert_allclose(
                    base_tr / a,
                    base_ref,
                    rtol=1e-4,
                    atol=1e-5,
                    err_msg=f"RevIN residual failed affine invariance for a={a}, b={b}",
                )
                np.testing.assert_allclose(
                    full_tr / a,
                    full_ref,
                    rtol=1e-4,
                    atol=1e-5,
                    err_msg=f"FutureConditionedSeqNet failed affine invariance for a={a}, b={b}",
                )

            # Verify zero-start window (all zeros) with non-zero training target std still yields finite non-clamped
            # residual response when driven by future input (e.g. drought inflow=0 followed by rain).
            zero_win = np.zeros((1, 12, 2), dtype=np.float32)
            _z_base, z_full = _run_forward(zero_win, base_train_std)
            self.assertTrue(np.all(np.isfinite(z_full)))
            self.assertGreater(float(np.max(np.abs(z_full))), 1e-4)

            # Verify legacy checkpoint loading without revin.train_target_std preserves initialized buffer!
            base_new = wm._build_torch_sequence_net(
                "dlinear_revin",
                seq_len=12,
                n_targets=2,
                n_exog=0,
                n_horizons=2,
                cfg={"predict_residuals": True, "kernel_size": 5},
                train_target_std=np.array([2.5, 4.0]),
            )
            legacy_tensors = {
                f"state.{k}": v.numpy().copy()
                for k, v in base_new.state_dict().items()
                if k != "revin.train_target_std"
            }
            reloaded = wm._load_torch_state_dict(base_new, legacy_tensors)
            np.testing.assert_allclose(
                reloaded.revin.train_target_std.numpy().reshape(-1),
                np.array([2.5, 4.0], dtype=np.float32),
                rtol=1e-6,
            )

    def test_prepare_torch_dataset_affine_scales_and_no_zero_clamp(self) -> None:
        t = np.arange(60, dtype=np.float64)
        y = 2.0 + np.sin(t / 4.0)
        ex = np.cos(t / 6.0)
        hist = np.column_stack([y, ex])

        ds_ref = wm._prepare_torch_sequence_dataset(hist, n_targets=1, horizons=[1, 2], config={"lookback": 8})
        self.assertNotIn("zm", ds_ref)
        self.assertNotIn("all_episodic", ds_ref)
        self.assertIn("train_target_std", ds_ref)

        for a, b in ((1000.0, 5000.0), (1e-4, 0.0), (1.0, -10.0)):
            h_tr = hist.copy()
            h_tr[:, 0] = a * h_tr[:, 0] + b
            ds_tr = wm._prepare_torch_sequence_dataset(h_tr, n_targets=1, horizons=[1, 2], config={"lookback": 8})
            np.testing.assert_allclose(ds_tr["train_target_std"] / a, ds_ref["train_target_std"], rtol=1e-5, atol=1e-8)
            np.testing.assert_allclose(ds_tr["sw"] / a, ds_ref["sw"], rtol=1e-4, atol=1e-7)

    def test_explicit_segment_id_and_contiguous_finite_runs_without_microcosm_constants(self) -> None:
        # 1. Explicit segment_id splits adjacent segments even with ZERO NaN gap between them!
        seg0 = np.column_stack([100.0 + np.arange(12, dtype=np.float64), np.zeros(12)])
        seg1 = np.column_stack([500.0 + np.arange(12, dtype=np.float64), np.ones(12)])
        joined = np.vstack([seg0, seg1])
        seg_ids = np.array([0] * 12 + [1] * 12, dtype=np.int64)

        runs = wm._extract_segment_runs(joined, n_targets=1, segment_id=seg_ids)
        self.assertEqual(runs, [(0, 11), (12, 23)])

        ds = wm._prepare_torch_sequence_dataset(
            joined, n_targets=1, horizons=[1, 3], config={}, segment_id=seg_ids
        )
        # Lookback must adapt to usable segment length (12 - 3 = 9), NOT hardcoded microcosm <= 4!
        self.assertEqual(ds["eff_lb"], 9)
        # Zero cross-segment leakage: every window's max-min stays strictly inside one segment's 12-unit span!
        yw = ds["yw"][:, :, 0]
        self.assertEqual(yw.shape[0], 18)  # 9 windows per segment * 2 segments
        self.assertLess(float(np.max(yw.max(axis=1) - yw.min(axis=1))), 15.0)

        # Inference tail slicing with explicit segment_id isolates segment 1 cleanly!
        tail = wm._slice_segment_history_tail(joined, n_targets=1, segment_id=seg_ids)
        self.assertEqual(tail.shape[0], 12)
        self.assertGreaterEqual(float(np.min(tail[:, 0])), 500.0)

        # 2. Explicit single continuous segment_id preserves lookback across an isolated sensor NaN!
        cont = np.arange(60, dtype=np.float64)[:, None]
        cont[30, 0] = np.nan
        cont_seg = np.zeros(60, dtype=np.int64)
        self.assertEqual(wm._extract_segment_runs(cont, n_targets=1, segment_id=cont_seg), [(0, 59)])
        sliced_cont = wm._slice_segment_history_tail(cont, n_targets=1, segment_id=cont_seg)
        self.assertEqual(sliced_cont.shape[0], 60)

        # 3. Absent segment_id segments strictly by contiguous finite runs even when run_len > 30!
        long_seg0 = 100.0 + np.arange(45, dtype=np.float64)[:, None]
        long_seg1 = 900.0 + np.arange(45, dtype=np.float64)[:, None]
        gapped = np.vstack([long_seg0, np.full((2, 1), np.nan), long_seg1])
        self.assertEqual(wm._extract_segment_runs(gapped, n_targets=1), [(0, 44), (47, 91)])
        ds_gapped = wm._prepare_torch_sequence_dataset(gapped, n_targets=1, horizons=[1, 2], config={})
        self.assertEqual(ds_gapped["eff_lb"], 24)
        yw_g = ds_gapped["yw"][:, :, 0]
        self.assertLess(float(np.max(yw_g.max(axis=1) - yw_g.min(axis=1))), 50.0)
        sliced_g = wm._slice_segment_history_tail(gapped, n_targets=1)
        self.assertEqual(sliced_g.shape[0], 45)
        self.assertGreaterEqual(float(np.min(sliced_g[:, 0])), 900.0)

        # 4. Length mismatch raises ValueError cleanly.
        with self.assertRaises(ValueError):
            wm._extract_segment_runs(joined, n_targets=1, segment_id=np.zeros(5, dtype=np.int64))

    def test_trailing_partial_nan_origin_and_multitarget_single_sensor_dropout(self) -> None:
        # 1. Multi-target continuous stream with a single-sensor dropout (1 of 2 targets NaN) MUST NOT shatter
        #    when segment_id is absent, whereas an all-target-NaN barrier MUST split segments!
        t = np.arange(40, dtype=np.float64)
        mt = np.column_stack([10.0 + t, 20.0 + 2.0 * t])
        mt[15, 1] = np.nan  # single-sensor dropout in target 1; target 0 is finite
        self.assertEqual(wm._extract_segment_runs(mt, n_targets=2), [(0, 39)])
        sliced_mid = wm._slice_segment_history_tail(mt, n_targets=2)
        self.assertEqual(sliced_mid.shape, (40, 2))

        # All-target-NaN barrier splits multi-target segments cleanly:
        mt_barrier = np.vstack([mt[:18], np.full((2, 2), np.nan), mt[20:]])
        self.assertEqual(wm._extract_segment_runs(mt_barrier, n_targets=2), [(0, 17), (20, 39)])

        # 2. Trailing partial-NaN at origin arr[-1] (target 1 NaN, target 0 finite) stays pinned at origin t:
        mt_partial_tail = mt_barrier.copy()
        mt_partial_tail[-1, 1] = np.nan
        sliced_partial = wm._slice_segment_history_tail(mt_partial_tail, n_targets=2)
        self.assertEqual(sliced_partial.shape, (20, 2))
        self.assertEqual(float(sliced_partial[-1, 0]), float(mt_partial_tail[-1, 0]))
        self.assertTrue(np.isnan(sliced_partial[-1, 1]))

        # 3. Trailing all-NaN origin row (e.g. missing observation at origin t) MUST NOT truncate arr[-1],
        #    keeping seasonal baseline lag (season_steps - h) aligned to exact origin timestamp t!
        season_steps = 6
        vals = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, np.nan], dtype=np.float64)[:, None]
        seg_tail_nan = np.vstack([np.full((4, 1), 9999.0), np.full((2, 1), np.nan), vals])
        sliced_nan_origin = wm._slice_segment_history_tail(seg_tail_nan, n_targets=1)
        # Must slice past the prior barrier (excluding 9999.0) AND preserve the trailing NaN origin row at index -1!
        self.assertEqual(sliced_nan_origin.shape, (8, 1))
        self.assertEqual(float(sliced_nan_origin[0, 0]), 100.0)
        self.assertTrue(np.isnan(sliced_nan_origin[-1, 0]))
        imp_y = wm._causal_impute_1d(sliced_nan_origin[:, 0], 0.0)[:, None]
        # Origin pos = 7; for h = 1 and season_steps = 6, lag = 5 -> pos - 5 = 2 -> 300.0 (not shifted to 200.0).
        base = wm._compute_origin_baseline(
            imp_y, imp_y.shape[0] - 1, horizons=[1], season_steps=season_steps, use_seasonal=np.array([[True]])
        )
        self.assertEqual(float(base[0, 0]), 300.0)

        # 4. Explicit segment_id with trailing negative/invalid origin row also keeps arr[-1] pinned at origin t!
        seg_ids = np.array([0, 0, 0, 0, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1], dtype=np.int64)
        sliced_seg_origin = wm._slice_segment_history_tail(seg_tail_nan, n_targets=1, segment_id=seg_ids)
        self.assertEqual(sliced_seg_origin.shape, (8, 1))
        self.assertEqual(float(sliced_seg_origin[0, 0]), 100.0)
        self.assertTrue(np.isnan(sliced_seg_origin[-1, 0]))

    def test_canonical_role_standalone_fallback_matches_protocol_contract(self) -> None:
        expected = {
            "outcome": "audit",
            "audit": "audit",
            "input": "environment",
            "inputs": "environment",
            "environment": "environment",
            "outside_weather": "environment",
            "exogenous": "environment",
            "forcing": "environment",
            "action": "action",
            "reactive_action": "action",
            "actuator": "action",
            "control": "action",
            "controller_vip": "action",
            "weather_forecast": "forecast",
            "forecast": "forecast",
            "nwp": "forecast",
            "state": "state",
            "community_state": "state",
            "population": "state",
            "target": "target",
            "calendar": "calendar",
            None: "other",
            "": "other",
            "unrecognized_label": "other",
        }
        for raw, want in expected.items():
            self.assertEqual(wm._canonical_role(raw), want, msg=f"worker_main._canonical_role({raw!r})")
            self.assertEqual(broker_mod.canonical_role(raw), want, msg=f"broker.canonical_role({raw!r})")

    def test_broker_and_builtin_sequence_roundtrip_with_segment_id(self) -> None:
        seg0 = np.column_stack([10.0 + 0.5 * np.arange(20), np.zeros(20)])
        seg1 = np.column_stack([1000.0 + 0.5 * np.arange(20), np.ones(20)])
        hist = np.vstack([seg0, seg1])
        seg_id = np.array([0] * 20 + [1] * 20, dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                spec = {"targets": ["y"], "horizons": [1, 2]}
                handle, _ = broker.fit_sequence(
                    "builtin_ridge_mlp",
                    hist,
                    spec,
                    segment_id=seg_id,
                    config={"lookback": 6},
                    seed=0,
                )
                # Predict at start of segment 1 (2 rows of seg1 preceded by seg0): segment_id prevents seg0 bleed!
                tail = np.vstack([seg0[-6:], seg1[:2]])
                tail_seg = np.array([0] * 6 + [1] * 2, dtype=np.int64)
                fc, _ = broker.predict_sequence(handle, tail, spec, segment_id=tail_seg)
                self.assertIn("y", fc)
                self.assertEqual(len(fc["y"]), 2)
                self.assertGreater(fc["y"][0], 500.0)

                # Also verify train_standalone + predict_artifact with explicit segment_id!
                art = broker.train_standalone(
                    name="seg_test_seq",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": hist, "segment_id": seg_id, "spec": spec},
                    config={"lookback": 6},
                    seed=0,
                )
                fc_art, _ = broker.predict_artifact(
                    art["digest"],
                    {"history_tail": tail, "segment_id": tail_seg},
                    spec=spec,
                )
                self.assertGreater(fc_art["y"][0], 500.0)
            finally:
                broker.close()

    def test_worker_main_runs_standalone_without_ecogym_on_pythonpath(self) -> None:
        worker_path = Path(wm.__file__).resolve()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(
            [sys.executable, str(worker_path), "--smoke", "builtin_ridge_mlp", "--device", "cpu"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])


class StructuredRegistrySearchTests(unittest.TestCase):
    def test_nlp_guessing_heuristics_removed_from_search_module(self) -> None:
        for removed in (
            "_MODEL_HUB_GENERIC_TOKENS",
            "_extract_query_refs",
            "_extract_bare_hf_repo",
            "_infer_hf_pipeline_tag",
            "_pypi_metadata_relevant",
            "_HF_INTENT_RE",
            "_PYPI_INTENT_RE",
        ):
            self.assertFalse(hasattr(search_mod, removed), f"heuristic {removed} should be removed")
        self.assertIn("search_hf_hub", search_mod.__all__)
        self.assertIn("search_pypi", search_mod.__all__)

    def test_search_hf_hub_structured_query_pipeline_repo_and_validation(self) -> None:
        # Empty input -> zero HTTP calls
        with patch("ecogym.episodes.search._http_fetch") as mock_http:
            self.assertEqual(search_mod.search_hf_hub(), [])
            mock_http.assert_not_called()

        # Path traversal / invalid repo_id rejected cleanly
        with self.assertRaises(ValueError):
            search_mod.search_hf_hub(repo_id="org/../secret")
        with self.assertRaises(ValueError):
            search_mod.search_hf_hub(repo_id="org/bad repo id")

        # Structured query + pipeline_tag passes exact query parameters and skips private repos
        list_payload = json.dumps(
            [
                {"id": "org/private-model", "private": True, "downloads": 999},
                {
                    "id": "org/model-a",
                    "downloads": 5000,
                    "likes": 25,
                    "pipeline_tag": "tabular-regression",
                    "library_name": "pytorch",
                    "tags": ["license:mit", "custom-tag"],
                    "gated": False,
                    "lastModified": "2026-03-01T12:00:00Z",
                },
                {
                    "id": "org/model-b",
                    "downloads": 1000,
                    "likes": 5,
                    "pipeline_tag": "tabular-regression",
                    "gated": True,
                },
            ]
        ).encode()
        seen_urls: list[str] = []
        seen_headers: list[dict[str, str]] = []

        def _fake_fetch(url: str, **kw: object) -> tuple[int, bytes]:
            seen_urls.append(url)
            seen_headers.append(dict(kw.get("headers") or {}))  # type: ignore[arg-type]
            return 200, list_payload

        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf_test_tok"}, clear=False),
            patch("ecogym.episodes.search._http_fetch", side_effect=_fake_fetch),
        ):
            res = search_mod.search_hf_hub("tabular", pipeline_tag="tabular-regression", limit=2, timeout=5.0)
        self.assertEqual(len(res), 2)
        self.assertEqual([r.title for r in res], ["org/model-a (HuggingFace)", "org/model-b (HuggingFace)"])
        self.assertIn("search=tabular", seen_urls[0])
        self.assertIn("pipeline_tag=tabular-regression", seen_urls[0])
        self.assertIn("limit=2", seen_urls[0])
        self.assertEqual(seen_headers[0].get("Authorization"), "Bearer hf_test_tok")
        self.assertIn("license:mit", res[0].snippet)
        self.assertIn("gated", res[1].snippet)

        # 404 on exact repo_id returns [] cleanly
        with patch("ecogym.episodes.search._http_fetch", return_value=(404, b"not found")):
            self.assertEqual(search_mod.search_hf_hub(repo_id="org/nonexistent"), [])

    def test_search_pypi_structured_exact_query_dedup_and_errors(self) -> None:
        # Empty input -> zero HTTP calls
        with patch("ecogym.episodes.search._http_fetch") as mock_http:
            self.assertEqual(search_mod.search_pypi(), [])
            mock_http.assert_not_called()

        # Unsafe package name rejected cleanly
        with self.assertRaises(ValueError):
            search_mod.search_pypi("../etc/passwd")

        # Multi-token query probes hyphenated and token candidates, skips 404s, and dedupes PEP-503 names
        def _fake_pypi(url: str, **_kw: object) -> tuple[int, bytes]:
            if url.endswith("/pypi/alpha-beta/json"):
                return 200, json.dumps(
                    {
                        "info": {"name": "alpha_beta", "version": "0.4.0", "summary": "Combined package."},
                        "urls": [{"upload_time_iso_8601": "2026-01-20T00:00:00Z"}],
                    }
                ).encode()
            if url.endswith("/pypi/beta/json"):
                return 200, json.dumps(
                    {
                        "info": {"name": "beta", "version": "2.0.0", "summary": "Beta package."},
                    }
                ).encode()
            return 404, b""

        with patch("ecogym.episodes.search._http_fetch", side_effect=_fake_pypi):
            res = search_mod.search_pypi(query="alpha beta", limit=5, timeout=5.0)
        self.assertEqual([r.title for r in res], ["alpha_beta 0.4.0 (PyPI)", "beta 2.0.0 (PyPI)"])
        self.assertEqual(res[0].page_age, "2026-01-20")

        # HTTP 429 raises RuntimeError
        with (
            patch("ecogym.episodes.search._http_fetch", return_value=(429, b"rate limit")),
            self.assertRaisesRegex(RuntimeError, "pypi HTTP 429"),
        ):
            search_mod.search_pypi("acme-pkg", timeout=5.0)


if __name__ == "__main__":
    unittest.main()
