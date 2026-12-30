"""Tests for V16 Autonomous Mode B Runtime: GPU sandbox, pure operator base, dual-track custom inference,
future-aware sequence trainers, single-task causal custom training, and TSFM future/circuit-breaker fixes.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.models import worker_main
from ecogym.episodes.models.artifacts import (
    MODEL_DEF_FILENAME,
    MODEL_TOOLS_MANIFEST_SCHEMA,
    ArtifactError,
    ArtifactStore,
    bundle_harness_with_artifacts,
    import_harness_bundle,
    validate_model_tools_manifest,
)
from ecogym.episodes.models.broker import (
    WARMUP_FAILURE_TTL,
    WARMUP_TIMEOUT_FAILURE_TTL,
    ModelBroker,
    WarmupCircuitBreakerOpen,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.catalog import (
    GENERIC_OPERATOR_PACKAGES,
    MODEL_PROFILES,
    OPTIONAL_PRETRAINED_PACKAGES,
    setup_model_runtime,
)
from ecogym.episodes.models.client_shim import generate_client_shim_source
from ecogym.episodes.models.config import (
    ModelToolsConfig,
    ModelToolsContext,
    validate_model_tools_config,
)
from ecogym.harness import AgentOptions, Harness, write_meta
from ecogym.harness import store as store_harness


def _load_shim_module() -> types.ModuleType:
    src = generate_client_shim_source()
    mod = types.ModuleType("_ecogym_models_v16_test")
    exec(compile(src, "ecogym_models.py", "exec"), mod.__dict__)
    return mod


class _FakePwdEntry:
    def __init__(self, name: str, uid: int, gid: int) -> None:
        self.pw_name = name
        self.pw_uid = uid
        self.pw_gid = gid


class SandboxGpuAndModelInferenceTests(unittest.TestCase):
    def test_custom_trainer_env_preserves_safe_nvidia_paths_and_strips_unsafe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            env_in = {
                "LD_LIBRARY_PATH": (
                    "/usr/lib64-nvidia:/tmp/evil:/usr/local/cuda/lib64:/root/secret:/usr/local/nvidia/lib64"
                ),
                "CUDA_VISIBLE_DEVICES": "0",
                "NVIDIA_VISIBLE_DEVICES": "all",
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            }
            with (
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx, "active_backend", return_value=None),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=True),
                mock.patch.object(sbx, "_path_exists", return_value=False),
                mock.patch.dict(os.environ, env_in, clear=False),
            ):
                env = sbx.custom_trainer_env(work, allow_gpu=True)
            self.assertEqual(
                env.get("LD_LIBRARY_PATH"),
                "/usr/lib64-nvidia:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
            )
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
            self.assertEqual(env.get("NVIDIA_VISIBLE_DEVICES"), "all")
            self.assertEqual(env.get("NVIDIA_DRIVER_CAPABILITIES"), "compute,utility")

            # Auto-discovers host /usr/lib64-nvidia even if LD_LIBRARY_PATH was empty on host.
            with (
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx, "active_backend", return_value=None),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=True),
                mock.patch.object(sbx, "_path_exists", side_effect=lambda p: str(p) == "/usr/lib64-nvidia"),
                mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": ""}, clear=False),
            ):
                env_auto = sbx.custom_trainer_env(work, allow_gpu=True)
            self.assertEqual(env_auto.get("LD_LIBRARY_PATH"), "/usr/lib64-nvidia")

            # When allow_gpu=False, masks CUDA_VISIBLE_DEVICES and strips NVIDIA vars.
            with (
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx, "active_backend", return_value=None),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=True),
                mock.patch.dict(os.environ, env_in, clear=False),
            ):
                env_cpu = sbx.custom_trainer_env(work, allow_gpu=False)
            self.assertEqual(env_cpu.get("CUDA_VISIBLE_DEVICES"), "")
            self.assertNotIn("LD_LIBRARY_PATH", env_cpu)
            self.assertNotIn("NVIDIA_VISIBLE_DEVICES", env_cpu)

    def test_nvidia_devices_diagnostic_returns_actionable_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp)
            ok0, reason0 = sbx.nvidia_devices_diagnostic(uid=1001, gid=1001, dev_root=dev)
            self.assertFalse(ok0)
            self.assertIn("/dev/nvidia", reason0)

            gpu0 = dev / "nvidia0"
            ctl = dev / "nvidiactl"
            gpu0.write_text("", encoding="utf-8")
            ctl.write_text("", encoding="utf-8")
            os.chmod(gpu0, 0o660)
            os.chmod(ctl, 0o660)
            ok1, reason1 = sbx.nvidia_devices_diagnostic(uid=65432, gid=65432, dev_root=dev)
            self.assertFalse(ok1)
            self.assertIn("nvidia0", reason1)
            self.assertIn("chmod a+rw", reason1)

            os.chmod(gpu0, 0o666)
            os.chmod(ctl, 0o666)
            ok2, reason2 = sbx.nvidia_devices_diagnostic(uid=65432, gid=65432, dev_root=dev)
            self.assertTrue(ok2)
            self.assertIn("nvidia0", reason2)

    def test_user_isolation_gpu_passthrough_and_confine_model_inference_readonly_artifact(self) -> None:
        backend = sbx.UserIsolationBackend()
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "home"
            eco_home.mkdir(mode=0o755)
            data_dir = base / "data"
            data_dir.mkdir(mode=0o755)
            cache_d = base / "cache"
            cache_d.mkdir(mode=0o755)
            scratch = base / "scratch"
            scratch.mkdir(mode=0o755)

            rt_root = base / "opt_model_py"
            (rt_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = rt_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(rt_root,),
                node_root=None,
                dsh=None,
                model_python=py_bin,
                model_python_roots=(rt_root,),
            )

            call_dir = scratch / "infer-1"
            ro_art = call_dir / "ro_artifact"
            work_dir = call_dir / "work"
            ro_art.mkdir(parents=True, mode=0o755)
            work_dir.mkdir(parents=True, mode=0o755)
            (ro_art / "model_def.py").write_text("x = 1\n", encoding="utf-8")
            (work_dir / "input.npz").write_text("in", encoding="utf-8")

            chowned: list[Path] = []

            def fake_chown(path: Path, uid: int, gid: int, *, follow_symlinks: bool = True) -> None:
                del uid, gid, follow_symlinks
                chowned.append(Path(path))

            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 1001, 1001))
            env_patch = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(cache_d),
                "ECOGYM_SCRATCH": str(scratch),
                "ECOGYM_SANDBOX_USER": "ecogym-agent",
                "LD_LIBRARY_PATH": "/usr/lib64-nvidia:/tmp/unsafe",
                "NVIDIA_VISIBLE_DEVICES": "0",
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx.os, "geteuid", return_value=os.geteuid()),
                mock.patch.object(sbx.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
                mock.patch.object(sbx, "pwd", fake_pwd),
                mock.patch.object(backend, "available", return_value=True),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=True),
                mock.patch.object(sbx, "_path_exists", side_effect=lambda p: Path(p).exists()),
                mock.patch.object(sbx.os, "chown", side_effect=fake_chown),
            ):
                cmd = backend.confine_model_inference(
                    work_dir, ro_art, rt, call_dir / "infer.sb", [str(py_bin), "runner.py"], allow_gpu=True
                )
            self.assertIn("LD_LIBRARY_PATH=/usr/lib64-nvidia", cmd)
            self.assertIn("NVIDIA_VISIBLE_DEVICES=0", cmd)
            self.assertNotIn("CUDA_VISIBLE_DEVICES=", cmd)
            # Protected roots locked to 0o700, work_dir chowned to sandbox user, ro_art NEVER chowned!
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(data_dir.stat().st_mode), 0o700)
            self.assertIn(work_dir, chowned)
            self.assertNotIn(ro_art, chowned)
            self.assertNotIn(ro_art / "model_def.py", chowned)

    def test_bubblewrap_confine_model_inference_ro_bind_and_no_net(self) -> None:
        backend = sbx.BubblewrapBackend()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            work_dir = base / "work"
            art_dir = base / "art"
            py_root = base / "py"
            work_dir.mkdir()
            art_dir.mkdir()
            (py_root / "bin").mkdir(parents=True)
            py_bin = py_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            rt = sbx.Runtime(
                python=py_bin, python_roots=(py_root,), node_root=None, dsh=None,
                model_python=py_bin, model_python_roots=(py_root,),
            )
            fake_dev = base / "nvidia0"
            fake_dev.write_text("", encoding="utf-8")
            with (
                mock.patch.object(backend, "available", return_value=True),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=True),
                mock.patch.object(sbx, "_nvidia_device_nodes", return_value=[fake_dev]),
                mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/usr/lib64-nvidia"}, clear=False),
            ):
                cmd = backend.confine_model_inference(
                    work_dir, art_dir, rt, base / "infer.sb", [str(py_bin), "run.py"], allow_gpu=True
                )
            self.assertIn("--unshare-net", cmd)
            self.assertIn("--ro-bind", cmd)
            self.assertIn(str(art_dir), cmd)
            self.assertIn("--bind", cmd)
            self.assertIn(str(work_dir), cmd)
            self.assertIn("--dev-bind", cmd)
            self.assertIn(str(fake_dev), cmd)
            self.assertIn("LD_LIBRARY_PATH=/usr/lib64-nvidia", cmd)

    def test_seatbelt_confine_model_inference_enforces_ro_artifact_and_denies_protected_and_net(self) -> None:
        if not sbx._SEATBELT.available():
            self.skipTest("macOS sandbox-exec not available")
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "eco_home"
            data_dir = base / "data_root"
            art_dir = base / "ro_artifact"
            work_dir = base / "work"
            for d in (eco_home, data_dir, art_dir, work_dir):
                d.mkdir(parents=True)
            (eco_home / "secret.txt").write_text("SECRET_HOME", encoding="utf-8")
            (data_dir / "hidden.csv").write_text("SECRET_DATA", encoding="utf-8")
            (art_dir / "weights.txt").write_text("WEIGHT_OK", encoding="utf-8")
            probe_py = art_dir / "probe.py"
            probe_py.write_text(
                "import json, socket\n"
                "from pathlib import Path\n"
                f"art = Path({str(art_dir)!r})\n"
                f"work = Path({str(work_dir)!r})\n"
                f"home_s = Path({str(eco_home / 'secret.txt')!r})\n"
                f"data_s = Path({str(data_dir / 'hidden.csv')!r})\n"
                "res = {'read_art': (art / 'weights.txt').read_text().strip()}\n"
                "(work / 'out.txt').write_text('WRITE_OK')\n"
                "res['wrote_work'] = (work / 'out.txt').read_text().strip()\n"
                "for key, fn in [\n"
                "    ('write_art_blocked', lambda: (art / 'hack.txt').write_text('bad')),\n"
                "    ('read_home_blocked', lambda: home_s.read_text()),\n"
                "    ('read_data_blocked', lambda: data_s.read_text()),\n"
                "    ('net_blocked', lambda: socket.create_connection(('127.0.0.1', 9), timeout=0.5)),\n"
                "]:\n"
                "    try:\n"
                "        fn()\n"
                "        res[key] = False\n"
                "    except OSError:\n"
                "        res[key] = True\n"
                "print(json.dumps(res))\n",
                encoding="utf-8",
            )
            py_exe = Path(sys.executable)
            roots = sbx._probe_python_roots(py_exe)
            rt = sbx.Runtime(
                python=py_exe,
                python_roots=roots,
                node_root=None,
                dsh=None,
                links=tuple(sbx.symlinks(py_exe)),
                model_python=py_exe,
                model_python_roots=roots,
            )
            with mock.patch.dict(
                os.environ,
                {"ECOGYM_HOME": str(eco_home), "ECOGYM_DATA_ROOT": str(data_dir)},
                clear=False,
            ):
                env = sbx.custom_trainer_env(work_dir, allow_gpu=False)
                cmd = sbx.confine_model_inference(
                    work_dir, art_dir, rt, base / "infer.sb", [str(py_exe), "-I", "-B", str(probe_py)], allow_gpu=False
                )
                proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(parsed["read_art"], "WEIGHT_OK")
            self.assertEqual(parsed["wrote_work"], "WRITE_OK")
            self.assertTrue(parsed["write_art_blocked"])
            self.assertTrue(parsed["read_home_blocked"])
            self.assertTrue(parsed["read_data_blocked"])
            self.assertTrue(parsed["net_blocked"])


class ConfigCatalogAndArtifactOpennessTests(unittest.TestCase):
    def test_model_pretrained_enabled_defaults_false_and_allows_custom_ids(self) -> None:
        cfg = ModelToolsConfig()
        self.assertFalse(cfg.model_tools_enabled)
        self.assertFalse(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)

        cfg_from_map = ModelToolsConfig.from_obj({"model_tools_enabled": True})
        self.assertFalse(cfg_from_map.model_pretrained_enabled)
        self.assertTrue(cfg_from_map.model_training_enabled)

        # Open autonomous custom model IDs validate cleanly under training=True.
        custom_cfg = ModelToolsConfig(
            model_tools_enabled=True,
            model_pretrained_enabled=False,
            model_training_enabled=True,
            enabled_models=("custom_tide", "custom_ode"),
        )
        validate_model_tools_config(custom_cfg)
        ctx = ModelToolsContext.from_config(custom_cfg)
        assert ctx is not None
        self.assertTrue(ctx.is_model_allowed("custom_tide"))
        self.assertTrue(ctx.is_model_allowed("custom_ode"))
        self.assertFalse(ctx.is_model_allowed("chronos3_cov"))

        # Default Mode B (empty enabled_models) enables training + custom IDs, disables pretrained.
        default_ctx = ModelToolsContext.from_config(ModelToolsConfig(model_tools_enabled=True))
        assert default_ctx is not None
        self.assertFalse(default_ctx.is_model_allowed("chronos3_cov"))
        self.assertTrue(default_ctx.is_model_allowed("lightgbm"))
        self.assertTrue(default_ctx.is_model_allowed("custom_neural_v1"))

        # Explicit model_pretrained_enabled=True continues to work for pretrained ablation.
        pre_ctx = ModelToolsContext.from_config(
            ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            )
        )
        assert pre_ctx is not None
        self.assertTrue(pre_ctx.is_model_allowed("chronos3_cov"))

        # Unsupported experimental catalog entry is still rejected.
        with self.assertRaisesRegex(ValueError, "unsupported/experimental"):
            validate_model_tools_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("chronos_lora",))
            )

    def test_catalog_pure_operator_base_and_zero_default_prefetch(self) -> None:
        required_ops = {
            "torch", "torchdiffeq", "lightgbm", "xgboost", "catboost",
            "scikit-learn", "scipy", "safetensors", "onnx", "onnxruntime",
        }
        core_pkgs = set(MODEL_PROFILES["core"])
        self.assertTrue(required_ops.issubset(core_pkgs), core_pkgs)
        self.assertEqual(MODEL_PROFILES["core"], GENERIC_OPERATOR_PACKAGES)
        # huggingface_hub is included strictly as the on-demand download client;
        # still ZERO pretrained foundation model packages in core profile!
        self.assertIn("huggingface_hub", MODEL_PROFILES["core"])
        for pre_pkg in ("chronos-forecasting", "tabicl", "tabpfn", "timesfm", "tirex-2"):
            self.assertFalse(any(pre_pkg in p for p in MODEL_PROFILES["core"]), f"unexpected {pre_pkg} in core")
        self.assertTrue(any("chronos-forecasting" in p for p in OPTIONAL_PRETRAINED_PACKAGES))

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)
            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                del kwargs
                seen_cmds.append(list(cmd))
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("ecogym.episodes.models.catalog.subprocess.run", side_effect=fake_run):
                res = setup_model_runtime(profile="core", python=fake_py)
            self.assertEqual(res["prefetched"], [])
            self.assertEqual(res["prefetch_errors"], {})
            self.assertFalse(any("snapshot_download" in " ".join(c) for c in seen_cmds))

    def test_artifact_store_custom_kinds_model_def_integrity_and_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home_a = root / "home_a"
            home_b = root / "home_b"
            store_a = ArtifactStore(home_a / "model_artifacts")

            # Track-1 ONNX auto-inference_track + custom kind + device_used
            onnx_manifest = store_a.save(
                name="custom_tide_v1",
                kind="custom_tide",
                trainer="custom:train_tide.py",
                weights=b"ONNX_DUMMY_BYTES",
                weights_filename="model.onnx",
                train_tasks=["task_a"],
                device_used="cuda",
            )
            self.assertEqual(onnx_manifest["kind"], "custom_tide")
            self.assertEqual(onnx_manifest["inference_track"], "onnx")
            self.assertEqual(onnx_manifest["device_used"], "cuda")
            store_a.verify(onnx_manifest["digest"])

            # Track-2 model_def.py + .safetensors
            model_def_src = (
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    return np.zeros((1,), dtype=np.float64)\n"
            )
            st_manifest = store_a.save(
                name="custom_ode_v1",
                kind="custom_ode",
                trainer="custom:train_ode.py",
                weights={"w": np.array([1.0, 2.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["task_a"],
                device_used="cpu",
            )
            self.assertEqual(st_manifest["inference_track"], "sandbox_py")
            self.assertEqual(st_manifest["model_def_file"], MODEL_DEF_FILENAME)
            self.assertEqual(len(st_manifest["model_def_sha256"]), 64)
            self.assertEqual(st_manifest["device_used"], "cpu")
            v_info = store_a.verify(st_manifest["digest"])
            self.assertIsNotNone(v_info["model_def_path"])
            self.assertEqual(store_a.read_model_def(st_manifest["digest"]), model_def_src)

            # Pickle weights still strictly forbidden even with model_def.py!
            with self.assertRaisesRegex(ArtifactError, "forbidden weight format"):
                store_a.save(
                    name="bad_pkl",
                    kind="custom_neural",
                    trainer="custom:bad.py",
                    weights=b"pickle",
                    weights_filename="model.pkl",
                    model_def=model_def_src,
                )

            # Invalid model_def Python syntax rejected at save time!
            with self.assertRaisesRegex(ArtifactError, "invalid Python syntax"):
                store_a.save(
                    name="bad_syntax",
                    kind="custom_neural",
                    trainer="custom:bad.py",
                    weights={"w": np.array([1.0], dtype=np.float64)},
                    model_def="def predict(:\n    pass\n",
                )

            # Bundle + import round-trip preserves model_def.py, inference_track, device_used!
            h_dir = root / "src_harness"
            (h_dir / "template").mkdir(parents=True)
            write_meta(
                h_dir, name="autonomous_ode", parent="", author="test", summary="track2 bundle", agent=AgentOptions()
            )
            (h_dir / "instructions.md").write_text("# Autonomous Harness\n", encoding="utf-8")
            (h_dir / "template" / "predictor.py").write_text(
                f"import ecogym_models\nDIG = {st_manifest['digest']!r}\n"
                "class Predictor:\n    def __init__(self, spec): self.spec = spec\n",
                encoding="utf-8",
            )
            (h_dir / "template" / "model_tools.json").write_text(
                json.dumps({
                    "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
                    "pretrained": [],
                    "trainers": [{"alias": "ode", "model_id": "custom_ode"}],
                    "artifacts": [{"alias": "a1", "digest": st_manifest["digest"]}],
                }),
                encoding="utf-8",
            )
            # validate_model_tools_manifest accepts custom trainer IDs.
            self.assertEqual(
                validate_model_tools_manifest(
                    json.loads((h_dir / "template" / "model_tools.json").read_text(encoding="utf-8")),
                    store=store_a,
                ),
                [],
            )
            bundle_path = root / "bundle.tar.gz"
            with mock.patch.dict(
                os.environ,
                {"ECOGYM_HOME": str(home_a), "ECOGYM_MODEL_ARTIFACT_DIR": str(home_a / "model_artifacts")},
                clear=False,
            ):
                h_stored = store_harness(Harness.load(h_dir))
                bundled = bundle_harness_with_artifacts(h_stored.digest, bundle_path, store=store_a)
                self.assertEqual(bundled["artifacts"], [st_manifest["digest"]])

            store_b = ArtifactStore(home_b / "model_artifacts")
            with mock.patch.dict(
                os.environ,
                {"ECOGYM_HOME": str(home_b), "ECOGYM_MODEL_ARTIFACT_DIR": str(home_b / "model_artifacts")},
                clear=False,
            ):
                imported = import_harness_bundle(bundle_path, store=store_b)
            self.assertEqual(imported["artifacts_imported"], [st_manifest["digest"]])
            self.assertEqual(store_b.read_model_def(st_manifest["digest"]), model_def_src)

            # Tampering with model_def.py breaks verification!
            md_file = store_a.artifact_dir(st_manifest["digest"]) / MODEL_DEF_FILENAME
            os.chmod(md_file, 0o644)
            md_file.write_text("def predict(*a): return [999.0]\n", encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "model_def.py SHA-256 mismatch"):
                store_a.verify(st_manifest["digest"])


class DualTrackInferenceAndSequenceFutureTests(unittest.TestCase):
    def test_track1_onnx_inference_cpu_default_lru_cache_and_forecasts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            art = store.save(
                name="onnx_tide",
                kind="custom_tide",
                trainer="custom:train_tide.py",
                weights=b"FAKE_ONNX_MODEL_BYTES",
                weights_filename="model.onnx",
                config={"targets": ["temp"], "horizons": [1, 3], "output_kind": "forecasts"},
                train_tasks=["t1"],
            )
            wpath = Path(store.verify(art["digest"])["weights_path"])
            manifest = store.get(art["digest"])
            assert manifest is not None

            sessions_created: list[dict[str, object]] = []

            class _FakeIO:
                def __init__(self, name: str, typ: str, shape: list[object]) -> None:
                    self.name = name
                    self.type = typ
                    self.shape = shape

            class _FakeSessionOptions:
                intra_op_num_threads = 1
                inter_op_num_threads = 1

            class _FakeInferenceSession:
                def __init__(self, path: str, sess_options=None, providers=None) -> None:
                    sessions_created.append({"path": path, "providers": list(providers or [])})

                def get_inputs(self):
                    return [
                        _FakeIO("history", "tensor(float)", ["batch", 4, 2]),
                        _FakeIO("future", "tensor(float)", ["batch", 2, 1]),
                    ]

                def get_outputs(self):
                    return [_FakeIO("forecasts", "tensor(float)", ["batch", 1, 2])]

                def run(self, _outputs, feed):
                    h = feed["history"]  # (B, 4, 2)
                    f = feed["future"]   # (B, 2, 1)
                    assert h.dtype == np.float32 and f.dtype == np.float32
                    # Predict last target value + 2 * future control at each horizon.
                    base = h[:, -1:, 0:1]
                    out = base + 2.0 * f[:, :, 0:1].transpose(0, 2, 1)
                    return [out.astype(np.float32)]

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
            fake_ort.InferenceSession = _FakeInferenceSession  # type: ignore[attr-defined]
            fake_ort.get_available_providers = lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"]  # type: ignore[attr-defined]

            worker_main._ARTIFACT_MODEL_LRU.clear()
            try:
                with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                    hist = np.array([[10.0, 1.0], [11.0, 1.0], [12.0, 1.0], [15.0, 1.0]], dtype=np.float64)
                    fut = np.array([[1.0], [3.0]], dtype=np.float64)
                    out1, meta1 = worker_main._predict_from_artifact(
                        wpath, manifest, {"history_tail": hist, "future": fut}, device="cuda",
                        spec={"targets": ["temp"], "horizons": [1, 3]},
                    )
                    out2, _meta2 = worker_main._predict_from_artifact(
                        wpath, manifest, {"history_tail": hist, "future": fut * 2.0}, device="cuda",
                        spec={"targets": ["temp"], "horizons": [1, 3]},
                    )
                self.assertEqual(meta1["output_kind"], "forecasts")
                # Default provider is safely CPUExecutionProvider even when device='cuda' unless opted in.
                self.assertEqual(len(sessions_created), 1)
                self.assertEqual(sessions_created[0]["providers"], ["CPUExecutionProvider"])
                np.testing.assert_allclose(out1["forecasts"], np.array([[17.0, 21.0]]), atol=1e-5)
                np.testing.assert_allclose(out2["forecasts"], np.array([[19.0, 27.0]]), atol=1e-5)
            finally:
                worker_main._ARTIFACT_MODEL_LRU.clear()

    def test_track2_sandboxed_model_def_inference_isolated_and_never_in_worker_main(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_home = root / "secret_home"
            secret_home.mkdir()
            secret_file = secret_home / "top_secret.txt"
            secret_file.write_text("DO_NOT_READ", encoding="utf-8")

            store = ArtifactStore(root / "arts")
            model_def_src = f'''
import json, struct
from pathlib import Path
import numpy as np

def _read_st(path):
    data = Path(path).read_bytes()
    hlen = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8:8+hlen].decode("utf-8"))
    out = {{}}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        lo, hi = info["data_offsets"]
        out[k] = np.frombuffer(data[8+hlen+lo:8+hlen+hi], dtype="<f8").reshape(tuple(info["shape"])).copy()
    return out

def predict(weights_path, arrays, manifest, spec):
    # Verify sandbox denies reading protected ECOGYM_HOME and denies writing artifact_dir.
    try:
        Path({str(secret_file)!r}).read_text(encoding="utf-8")
        raise AssertionError("SANDBOX ESCAPE: read ECOGYM_HOME!")
    except OSError:
        pass
    try:
        (Path(weights_path).parent / "pwned.txt").write_text("bad", encoding="utf-8")
        raise AssertionError("SANDBOX ESCAPE: wrote to read-only artifact_dir!")
    except OSError:
        pass
    w = _read_st(weights_path)
    hist = arrays["history_tail"]
    fut = arrays.get("future")
    last_y = float(hist[-1, 0])
    scale = float(w["scale"][0])
    bias = float(w["bias"][0])
    if fut is not None:
        vals = [last_y + scale * float(fut[i, 0]) + bias for i in range(fut.shape[0])]
    else:
        vals = [last_y + bias]
    tgt = (spec or {{}}).get("targets", ["y"])[0]
    return {{tgt: vals}}
'''
            art = store.save(
                name="custom_ode_track2",
                kind="custom_ode",
                trainer="custom:train_ode.py",
                weights={"scale": np.array([2.5], dtype=np.float64), "bias": np.array([0.5], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["task_1"],
            )
            manifest = store.get(art["digest"])
            assert manifest is not None
            wpath = Path(store.verify(art["digest"])["weights_path"])

            # Defense-in-depth: resident worker_main MUST refuse Track-2 model_def artifacts!
            with self.assertRaisesRegex(PermissionError, "sandbox.confine_model_inference"):
                worker_main._load_artifact_model_cached(wpath, manifest, "cpu")

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                with mock.patch.dict(os.environ, {"ECOGYM_HOME": str(secret_home)}, clear=False):
                    hist = np.array([[10.0], [12.0]], dtype=np.float64)
                    fut_a = np.array([[1.0], [2.0]], dtype=np.float64)
                    fut_b = np.array([[4.0], [6.0]], dtype=np.float64)
                    spec = {"targets": ["temp"], "horizons": [1, 2]}

                    out_a, hit_a = broker.predict_artifact(
                        art["digest"], {"history_tail": hist, "future": fut_a}, spec=spec
                    )
                    self.assertFalse(hit_a)
                    self.assertAlmostEqual(out_a["temp"][0], 12.0 + 2.5 * 1.0 + 0.5, places=6)
                    self.assertAlmostEqual(out_a["temp"][1], 12.0 + 2.5 * 2.0 + 0.5, places=6)

                    # Second identical call hits LRU cache.
                    out_a2, hit_a2 = broker.predict_artifact(
                        art["digest"], {"history_tail": hist, "future": fut_a}, spec=spec
                    )
                    self.assertTrue(hit_a2)
                    self.assertEqual(out_a2, out_a)

                    # Counterfactual perturbation of future changes prediction cleanly.
                    out_b, hit_b = broker.predict_artifact(
                        art["digest"], {"history_tail": hist, "future": fut_b}, spec=spec
                    )
                    self.assertFalse(hit_b)
                    self.assertAlmostEqual(out_b["temp"][0], 12.0 + 2.5 * 4.0 + 0.5, places=6)
                    self.assertAlmostEqual(out_b["temp"][1], 12.0 + 2.5 * 6.0 + 0.5, places=6)
            finally:
                broker.close()

    def test_fit_sequence_and_predict_sequence_use_future_and_reorder_future_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                rng = np.random.default_rng(42)
                t_len = 80
                ctrl = rng.uniform(-2.0, 2.0, size=(t_len, 2))
                y = np.zeros(t_len, dtype=np.float64)
                y[0] = 20.0
                for t in range(1, t_len):
                    # Next value responds strongly (+3.0) to ctrl[t, 0] (known future control).
                    y[t] = 0.5 * y[t - 1] + 10.0 + 3.0 * ctrl[t, 0] - 0.5 * ctrl[t, 1]
                hist = np.column_stack([y, ctrl])
                spec = {"targets": ["air_temp"], "horizons": [1, 2]}

                handle, _ = broker.fit_sequence(
                    "builtin_ridge_mlp",
                    hist,
                    spec,
                    future=ctrl,
                    future_columns=["heat_sp", "vent_sp"],
                    session_id="s_fut",
                    config={"lookback": 6},
                    seed=0,
                )
                tail = hist[-6:]
                fut_low = np.array([[-2.0, 0.0], [-2.0, 0.0]], dtype=np.float64)
                fut_high = np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float64)
                pred_low, _ = broker.predict_sequence(
                    handle, tail, spec, future=fut_low, future_columns=["heat_sp", "vent_sp"], session_id="s_fut"
                )
                pred_high, _ = broker.predict_sequence(
                    handle, tail, spec, future=fut_high, future_columns=["heat_sp", "vent_sp"], session_id="s_fut"
                )
                self.assertGreater(pred_high["air_temp"][0], pred_low["air_temp"][0] + 4.0)

                # Reordered future_columns must yield identical prediction.
                fut_high_swapped = fut_high[:, [1, 0]]
                pred_swapped, _ = broker.predict_sequence(
                    handle,
                    tail,
                    spec,
                    future=fut_high_swapped,
                    future_columns=["vent_sp", "heat_sp"],
                    session_id="s_fut",
                )
                np.testing.assert_allclose(pred_swapped["air_temp"], pred_high["air_temp"], atol=1e-6)

                # Also verify client_shim fit_sequence / predict_sequence forward future + future_columns.
                shim = _load_shim_module()
                ipc_dir = root / "seq_ipc"
                ipc_dir.mkdir()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, model_device="cpu"),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )

                class _SeqRpc:
                    @staticmethod
                    def call(method, payload):
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="s_shim_seq",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=["air_temp", "heat_sp", "vent_sp"],
                            fit_time=np.arange(t_len, dtype=np.int64),
                            fit_values=hist,
                            stage_time=np.arange(t_len, t_len + 2, dtype=np.int64),
                            stage_values=hist[-2:],
                            step="1h",
                            spec=spec,
                            position=0,
                            context=ctx,
                        )

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _SeqRpc}),
                    mock.patch.dict(
                        os.environ,
                        {"ECOGYM_JUDGE_MODEL_RPC": "1", "ECOGYM_JUDGE_IPC_DIR": str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    sh_h = shim.fit_sequence(
                        "builtin_ridge_mlp",
                        hist,
                        spec,
                        future=ctrl,
                        future_columns=["heat_sp", "vent_sp"],
                        config={"lookback": 6},
                        seed=0,
                    )
                    sh_hi = shim.predict_sequence(
                        sh_h, tail, future=fut_high, future_columns=["heat_sp", "vent_sp"], spec=spec
                    )
                    np.testing.assert_allclose(sh_hi["air_temp"], pred_high["air_temp"], atol=1e-6)
            finally:
                broker.close()


class SingleTaskCausalCustomModelAndTsfmFixesTests(unittest.TestCase):
    def test_fit_custom_model_and_predict_custom_model_via_judge_rpc_and_http(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available on this host")
        script_source = '''
import numpy as np

def fit(history, spec, future=None, config=None):
    y = history[:, 0]
    if future is not None and future.ndim == 2 and future.shape[0] == history.shape[0]:
        X = np.column_stack([y[:-1], future[1:, 0], np.ones(len(y) - 1)])
        w, *_ = np.linalg.lstsq(X, y[1:], rcond=None)
    else:
        w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return {"w": w.astype(np.float64)}, {"n_rows": int(history.shape[0])}

def predict(weights, history, spec, future=None, meta=None):
    w = weights["w"]
    cur = float(history[-1, 0])
    horizons = spec.get("horizons") or [1]
    preds = []
    for idx, _h in enumerate(horizons):
        u = float(future[idx, 0]) if (future is not None and idx < future.shape[0]) else 0.0
        cur = float(w[0] * cur + w[1] * u + w[2])
        preds.append(cur)
    tgt = (spec.get("targets") or ["y"])[0]
    return {tgt: preds}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # Autonomous Mode B default: pretrained=False, training=True!
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )
                assert ctx is not None
                self.assertFalse(ctx.config.model_pretrained_enabled)

                rng = np.random.default_rng(7)
                t_n = 50
                u = rng.uniform(-1.0, 1.0, size=(t_n, 1))
                y = np.zeros(t_n, dtype=np.float64)
                y[0] = 10.0
                for t in range(1, t_n):
                    y[t] = 0.8 * y[t - 1] + 4.0 * u[t, 0] + 2.0
                hist = np.column_stack([y, u])
                spec = {"targets": ["temp"], "horizons": [1, 2]}

                # 1. Test through client_shim + judge reverse-RPC (causal_stream/3)
                shim = _load_shim_module()
                ipc_dir = root / "judge_ipc"
                ipc_dir.mkdir()

                class _RpcBridge:
                    @staticmethod
                    def call(method, payload):
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="s_judge",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=["temp", "ctrl"],
                            fit_time=np.arange(t_n, dtype=np.int64),
                            fit_values=hist,
                            stage_time=np.arange(t_n, t_n + 2, dtype=np.int64),
                            stage_values=hist[-2:],
                            step="1h",
                            spec=spec,
                            position=0,
                            context=ctx,
                        )

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _RpcBridge}),
                    mock.patch.dict(
                        os.environ,
                        {"ECOGYM_JUDGE_MODEL_RPC": "1", "ECOGYM_JUDGE_IPC_DIR": str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    handle = shim.fit_custom_model(script_source, hist, spec, future=u, timeout=30.0)
                    self.assertTrue(handle.startswith("cust_"))
                    fc_lo = shim.predict_custom_model(
                        handle, hist[-4:], spec, future=np.array([[-1.0], [-1.0]], dtype=np.float64)
                    )
                    fc_hi = shim.predict_custom_model(
                        handle, hist[-4:], spec, future=np.array([[1.0], [1.0]], dtype=np.float64)
                    )
                    # Delta at h=1 should be ~ 4.0 * (1.0 - (-1.0)) = 8.0!
                    self.assertAlmostEqual(fc_hi["temp"][0] - fc_lo["temp"][0], 8.0, places=3)

                # 2. Test through client_shim + HTTP broker
                info = broker.register_http_session(context=ctx)
                try:
                    with mock.patch.dict(
                        os.environ,
                        {
                            "ECOGYM_JUDGE_MODEL_RPC": "0",
                            "ECOGYM_MODEL_BROKER_URL": info["url"],
                            "ECOGYM_MODEL_BROKER_API_TOKEN": info["token"],
                        },
                        clear=False,
                    ):
                        h_http = shim.fit_custom_model(script_source, hist, spec, future=u, timeout=30.0)
                        fc_http = shim.predict_custom_model(
                            h_http, hist[-4:], spec, future=np.array([[1.0], [1.0]], dtype=np.float64)
                        )
                        self.assertAlmostEqual(fc_http["temp"][0], fc_hi["temp"][0], places=4)
                finally:
                    broker.unregister_http_session(info["token"])

                # 3. Blocked when model_training_enabled=False
                ctx_no_train = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=True,
                        model_training_enabled=False,
                    ),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )
                res_denied = broker.handle_judge_call(
                    "fit_custom_model",
                    {"script_source": script_source, "spec": spec},
                    session_id="s_denied",
                    ipc_dir=ipc_dir,
                    stage="calibration_uq",
                    columns=["temp", "ctrl"],
                    fit_time=np.arange(t_n, dtype=np.int64),
                    fit_values=hist,
                    stage_time=np.arange(t_n, t_n + 2, dtype=np.int64),
                    stage_values=hist[-2:],
                    step="1h",
                    spec=spec,
                    position=0,
                    context=ctx_no_train,
                )
                self.assertFalse(res_denied["ok"])
                self.assertIn("PermissionError", res_denied["error"])
            finally:
                broker.close()

    def test_fit_custom_model_rejects_symlink_output_directory_escape(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside_target"
            outside.mkdir()
            (outside / "fit_result.json").write_text(
                json.dumps({"ok": True, "weights_file": "stolen.npz", "device_used": "cpu"}),
                encoding="utf-8",
            )
            np.savez(outside / "stolen.npz", secret=np.array([42.0], dtype=np.float64))
            malicious_script = f'''
import os, shutil
from pathlib import Path
import numpy as np

def fit(history, spec, future=None, config=None):
    out_dir = Path.cwd() / "output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.symlink({str(outside)!r}, out_dir)
    return {{"w": np.array([1.0], dtype=np.float64)}}

def predict(weights, history, spec, future=None, meta=None):
    return np.zeros((1,), dtype=np.float64)
'''
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                hist = np.ones((10, 2), dtype=np.float64)
                spec = {"targets": ["y"], "horizons": [1]}
                # Sandbox runner either fails writing into outside symlink (Seatbelt) or host fails closed with
                # PermissionError before reading fit_result.json; also test host-side guard directly when runner
                # exits 0 after replacing output/ with a symlink.
                with self.assertRaises((PermissionError, RuntimeError)):
                    broker.fit_custom_model(malicious_script, hist, spec, session_id="s_sym", timeout=30.0)

                # Explicitly verify host-side PermissionError when subprocess replaces output/ and exits 0.
                def _fake_popen(cmd, *, cwd, **kwargs):
                    del cmd, kwargs
                    od = Path(cwd) / "output"
                    if od.exists():
                        import shutil as _sh

                        _sh.rmtree(od)
                    os.symlink(str(outside), od)

                    class _DoneProc:
                        pid = 999999
                        returncode = 0

                        def __init__(self) -> None:
                            import io as _io

                            self.stdout = _io.BytesIO(b"")
                            self.stderr = _io.BytesIO(b"")

                        def poll(self):
                            return 0

                        def wait(self, timeout=None):
                            del timeout
                            return 0

                    return _DoneProc()

                with (
                    mock.patch("ecogym.episodes.models.broker.subprocess.Popen", side_effect=_fake_popen),
                    self.assertRaisesRegex(PermissionError, "symlink"),
                ):
                    broker.fit_custom_model(
                        "def fit(h, s, f=None, c=None): return {}\n"
                        "def predict(w, h, s, f=None): return [0.0]\n",
                        hist,
                        spec,
                        session_id="s_sym2",
                        timeout=30.0,
                    )
            finally:
                broker.close()

    def test_forecast_tsfm_use_known_future_none_auto_enables_and_false_disables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=True,
                        enabled_models=("chronos3_cov",),
                    ),
                    cache=broker.cache,
                )
                seen_stage_futures: list[object] = []

                def _fake_warmup(*args, **kwargs):
                    seen_stage_futures.append(kwargs.get("stage_future"))
                    return {
                        "forecasts": np.ones((3, 1, 2), dtype=np.float64),
                        "cache_hit": True,
                        "stage_key": "k",
                    }

                stage_fut = np.ones((3, 2, 1), dtype=np.float64)
                spec_v2 = {"targets": ["y"], "horizons": [1, 2], "known_future_columns": ["u"]}
                spec_v1 = {"targets": ["y"], "horizons": [1, 2]}
                common = dict(
                    session_id="s_ukf",
                    ipc_dir=root / "ipc",
                    stage="calibration_uq",
                    columns=["y", "u"],
                    fit_time=np.arange(10, dtype=np.int64),
                    fit_values=np.ones((10, 2)),
                    stage_time=np.arange(10, 13, dtype=np.int64),
                    stage_values=np.ones((3, 2)),
                    step="1h",
                    position=0,
                    context=ctx,
                )
                with mock.patch.object(broker, "warmup_stage_tsfm", side_effect=_fake_warmup):
                    # 1. Default omitted (None) + known_future_columns -> auto-enables stage_future!
                    r1 = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_cov", "source": "raw_history"},
                        spec=spec_v2,
                        stage_future=stage_fut,
                        future_columns=["u"],
                        **common,
                    )
                    self.assertTrue(r1["ok"], r1.get("error"))
                    self.assertIs(seen_stage_futures[-1], stage_fut)

                    # 2. Explicit use_known_future=False -> forces past-only (stage_future=None)!
                    r2 = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_cov", "source": "raw_history", "use_known_future": False},
                        spec=spec_v2,
                        stage_future=stage_fut,
                        future_columns=["u"],
                        **common,
                    )
                    self.assertTrue(r2["ok"], r2.get("error"))
                    self.assertIsNone(seen_stage_futures[-1])

                    # 3. v1 task with no known_future_columns & no future_columns -> stage_future=None
                    r3 = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_cov", "source": "raw_history"},
                        spec=spec_v1,
                        stage_future=None,
                        future_columns=(),
                        **common,
                    )
                    self.assertTrue(r3["ok"], r3.get("error"))
                    self.assertIsNone(seen_stage_futures[-1])

                # Also verify client_shim omits key when None, sends False when explicit False.
                shim = _load_shim_module()
                wire_calls: list[dict[str, object]] = []

                class _FakeRpc:
                    @staticmethod
                    def call(_method, payload):
                        wire_calls.append(dict(payload))
                        return {"ok": True, "result": {"forecasts": {"y": [1.0, 2.0]}}}

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeRpc}),
                    mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "1"}, clear=False),
                ):
                    shim.forecast_tsfm("chronos3_cov", np.ones((5, 2)), spec_v2, use_raw_history=True)
                    shim.forecast_tsfm(
                        "chronos3_cov", np.ones((5, 2)), spec_v2, use_raw_history=True, use_known_future=False
                    )
                self.assertNotIn("use_known_future", wire_calls[0])
                self.assertIs(wire_calls[1]["use_known_future"], False)
            finally:
                broker.close()

    def test_tsfm_circuit_breaker_metadata_clear_and_bypass(self) -> None:
        self.assertLessEqual(WARMUP_TIMEOUT_FAILURE_TTL, WARMUP_FAILURE_TTL)
        self.assertLess(WARMUP_FAILURE_TTL, 1800.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            fit_t = np.arange(0, 12, dtype=np.int64)
            fit_v = np.ones((12, 1), dtype=np.float64)
            st_t = np.arange(12, 15, dtype=np.int64)
            st_v = np.ones((3, 1), dtype=np.float64)
            spec = {"targets": ["y"], "horizons": [1, 2]}
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_device="cpu",
                    enabled_models=("chronos3_cov",),
                ),
                cache=broker.cache,
            )
            try:
                # V41: transient TimeoutError MUST NOT open the warmup circuit breaker.
                with (
                    mock.patch.object(
                        broker, "_worker_call_with_arrays", side_effect=TimeoutError("simulated timeout")
                    ),
                    self.assertRaises(TimeoutError),
                ):
                    broker.warmup_stage_tsfm(
                        "chronos3_cov", stage="calibration_uq", columns=["y"],
                        fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                        step="1h", spec=spec, context_length=6, timeout=30.0,
                    )
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])

                # Deterministic model/CUDA failure DOES open the warmup circuit breaker.
                with (
                    mock.patch.object(
                        broker, "_worker_call_with_arrays", side_effect=RuntimeError("CUDA out of memory")
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    broker.warmup_stage_tsfm(
                        "chronos3_cov", stage="calibration_uq", columns=["y"],
                        fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                        step="1h", spec=spec, context_length=6, timeout=30.0,
                    )

                status = broker.warmup_circuit_breaker_status()
                self.assertEqual(len(status), 1)
                self.assertEqual(status[0]["model_id"], "chronos3_cov")
                self.assertFalse(status[0]["is_timeout"])

                with self.assertRaises(WarmupCircuitBreakerOpen) as exc_ctx:
                    broker.warmup_stage_tsfm(
                        "chronos3_cov", stage="calibration_uq", columns=["y"],
                        fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                        step="1h", spec=spec, context_length=6, timeout=30.0,
                    )
                self.assertEqual(exc_ctx.exception.model_id, "chronos3_cov")
                self.assertFalse(exc_ctx.exception.is_timeout)

                # Judge call surfaces explicit circuit_breaker_open metadata!
                res = broker.handle_judge_call(
                    "forecast_tsfm",
                    {"model_id": "chronos3_cov", "source": "raw_history", "context_length": 6},
                    session_id="s_cb",
                    ipc_dir=root / "ipc",
                    stage="calibration_uq",
                    columns=["y"],
                    fit_time=fit_t,
                    fit_values=fit_v,
                    stage_time=st_t,
                    stage_values=st_v,
                    step="1h",
                    spec=spec,
                    position=0,
                    context=ctx,
                    timeout=30.0,
                )
                self.assertFalse(res["ok"])
                self.assertTrue(res.get("circuit_breaker_open"))
                self.assertEqual(res["circuit_breaker"]["model_id"], "chronos3_cov")

                # Client shim attaches structured circuit_breaker metadata on ModelToolError!
                shim = _load_shim_module()

                class _CbRpc:
                    @staticmethod
                    def call(_method, _payload):
                        return res

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _CbRpc}),
                    mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "1"}, clear=False),
                    self.assertRaises(shim.ModelToolError) as mte,
                ):
                    shim.forecast_tsfm("chronos3_cov", fit_v, spec, use_raw_history=True)
                self.assertIn("[circuit_breaker_open]", str(mte.exception))
                self.assertIsNotNone(mte.exception.circuit_breaker)
                self.assertEqual(mte.exception.circuit_breaker["model_id"], "chronos3_cov")

                # bypass_circuit_breaker=True allows clean retry; clear_warmup_failures resets table.
                fake_out = {"forecasts": np.full((3, 1, 2), 7.0, dtype=np.float64)}
                with mock.patch.object(broker, "_worker_call_with_arrays", return_value=({"guard": {}}, fake_out)):
                    ok_res = broker.warmup_stage_tsfm(
                        "chronos3_cov", stage="calibration_uq", columns=["y"],
                        fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                        step="1h", spec=spec, context_length=6, timeout=30.0,
                        bypass_circuit_breaker=True,
                    )
                self.assertFalse(ok_res["cache_hit"])
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])
                self.assertEqual(broker.clear_warmup_failures(), 0)
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
