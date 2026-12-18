"""Unit & integration tests for dataset readiness, holdout/LODO reporting, start_evolution 400 guard, and Web UI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.domains import load_domains
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service, _dataset_ready, _suite_entry, make_server
from ecogym.task.spec import task_spec
from ecogym.task.suite import suite_spec

CLIENT_JS = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _suite_episodes_by_dataset(suite_id: str, side: str) -> dict[str, list[str]]:
    suite = suite_spec(suite_id)
    refs = suite.train if side == "train" else suite.holdout
    grouped: dict[str, list[str]] = {}
    for ref in refs:
        spec = task_spec(ref)
        grouped.setdefault(spec.dataset, []).extend(spec.episodes)
    return grouped


def _write_episode_dirs(data_root: Path, dataset_id: str, episodes: list[str], *, gz: bool = False) -> None:
    ds = dataset_spec(dataset_id)
    assert "/" in ds.episodes, f"expected per-episode directory layout for {dataset_id}"
    filename = ds.episodes.rsplit("/", 1)[-1]
    if gz and not filename.endswith(".gz"):
        filename += ".gz"
    base = data_root / ds.path
    for ep in episodes:
        ep_dir = base / ep
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / filename).write_text("time,val\n", encoding="utf-8")


class ServiceReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def _env(self, root: Path) -> dict[str, str]:
        data_dir = root / "data"
        cache_dir = root / "cache"
        data_dir.mkdir(exist_ok=True)
        cache_dir.mkdir(exist_ok=True)
        return {"ECOGYM_DATA_ROOT": str(data_dir), "ECOGYM_CACHE_DIR": str(cache_dir)}

    def test_dataset_ready_cache_fallback_when_raw_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            cache_root = Path(env["ECOGYM_CACHE_DIR"])
            train_res = _suite_episodes_by_dataset("hydrology.resopsus.control@1", "train")["resopsus_reservoir_daily"]

            with patch.dict(os.environ, env, clear=False):
                # Absent raw dir and absent cache -> False
                self.assertFalse(_dataset_ready("resopsus_reservoir_daily"))
                self.assertFalse(_dataset_ready("resopsus_reservoir_daily", required_episodes=train_res))

                # Partial cached .npz (only first 2 reservoirs) -> True without required_episodes, False with all 8
                partial_npz = cache_root / "resopsus_reservoir_daily-00000000000000000001.npz"
                np.savez(partial_npz, episode_ids=np.array(train_res[:2], dtype=str))
                self.assertTrue(_dataset_ready("resopsus_reservoir_daily"))
                self.assertFalse(_dataset_ready("resopsus_reservoir_daily", required_episodes=train_res))

                # Complete cached .npz covering all required episodes -> True even while raw dir is still absent!
                full_npz = cache_root / "resopsus_reservoir_daily-00000000000000000002.npz"
                np.savez(full_npz, episode_ids=np.array(train_res, dtype=str))
                self.assertTrue(_dataset_ready("resopsus_reservoir_daily", required_episodes=train_res))

    def test_partial_station_and_auxiliary_only_directories_are_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            data_root = Path(env["ECOGYM_DATA_ROOT"])

            with patch.dict(os.environ, env, clear=False):
                # 1. Bundled microcosm is always ready on a fresh install
                mc = _suite_entry(suite_spec("microcosm.control.world_model@1"))
                self.assertTrue(mc["data_ready"])
                self.assertTrue(mc["train_data_ready"])
                self.assertTrue(mc["holdout_data_ready"])
                self.assertEqual(mc["missing_datasets"], [])
                self.assertEqual(mc["holdout_missing_datasets"], [])

                # 2. Hydrology partial reservoirs (only 2 of 8 train) -> NOT ready
                hydro_train = _suite_episodes_by_dataset("hydrology.resopsus.control@1", "train")[
                    "resopsus_reservoir_daily"
                ]
                hydro_hold = _suite_episodes_by_dataset("hydrology.resopsus.control@1", "holdout")[
                    "resopsus_reservoir_daily"
                ]
                _write_episode_dirs(data_root, "resopsus_reservoir_daily", hydro_train[:2])
                entry = _suite_entry(suite_spec("hydrology.resopsus.control@1"))
                self.assertFalse(entry["train_data_ready"])
                self.assertFalse(entry["data_ready"])
                self.assertEqual(entry["train_missing_datasets"], ["resopsus_reservoir_daily"])

                # Adding remaining train reservoirs makes train ready, but holdout still missing -> data_ready False
                _write_episode_dirs(data_root, "resopsus_reservoir_daily", hydro_train[2:])
                entry = _suite_entry(suite_spec("hydrology.resopsus.control@1"))
                self.assertTrue(entry["train_data_ready"])
                self.assertFalse(entry["holdout_data_ready"])
                self.assertFalse(entry["data_ready"])
                self.assertEqual(entry["holdout_missing_datasets"], ["resopsus_reservoir_daily"])
                self.assertEqual(entry["missing_datasets"], ["resopsus_reservoir_daily"])

                # Adding holdout reservoirs makes full suite ready
                _write_episode_dirs(data_root, "resopsus_reservoir_daily", hydro_hold)
                entry = _suite_entry(suite_spec("hydrology.resopsus.control@1"))
                self.assertTrue(entry["data_ready"])
                self.assertEqual(entry["missing_datasets"], [])

                # 3. USGS shared forecast file only (no water_quality.csv) -> NOT ready
                usgs_dir = data_root / dataset_spec("usgs_river_hourly").path
                usgs_dir.mkdir(parents=True, exist_ok=True)
                (usgs_dir / "nwp_forecasts.csv").write_text("time,val\n", encoding="utf-8")
                self.assertFalse(_suite_entry(suite_spec("aquatics.usgs.hourly@1"))["data_ready"])

                usgs_train = _suite_episodes_by_dataset("aquatics.usgs.hourly@1", "train")["usgs_river_hourly"]
                usgs_hold = _suite_episodes_by_dataset("aquatics.usgs.hourly@1", "holdout")["usgs_river_hourly"]
                _write_episode_dirs(data_root, "usgs_river_hourly", usgs_train[:3], gz=True)
                self.assertFalse(_suite_entry(suite_spec("aquatics.usgs.hourly@1"))["train_data_ready"])

                _write_episode_dirs(data_root, "usgs_river_hourly", usgs_train[3:] + usgs_hold, gz=True)
                self.assertTrue(_suite_entry(suite_spec("aquatics.usgs.hourly@1"))["data_ready"])

                # 4. NEON auxiliary weather / gefs files only (no targets) -> NOT ready
                neon_dir = data_root / dataset_spec("neon_aquatics_daily").path
                (neon_dir / "gefs").mkdir(parents=True, exist_ok=True)
                (neon_dir / "weather.csv").write_text("time,val\n", encoding="utf-8")
                (neon_dir / "gefs" / "part-0.parquet").write_bytes(b"PAR1")
                self.assertFalse(_suite_entry(suite_spec("aquatics.neon.daily@1"))["data_ready"])

                # Partial per-site targets (1 of 8 sites) -> NOT ready
                neon_train = _suite_episodes_by_dataset("aquatics.neon.daily@1", "train")["neon_aquatics_daily"]
                (neon_dir / neon_train[0]).mkdir(parents=True, exist_ok=True)
                (neon_dir / neon_train[0] / "targets.csv").write_text("time,val\n", encoding="utf-8")
                self.assertFalse(_suite_entry(suite_spec("aquatics.neon.daily@1"))["train_data_ready"])

                # Root NEON targets panel archive -> ready
                (neon_dir / "aquatics-targets.csv.gz").write_bytes(b"gz")
                self.assertTrue(_suite_entry(suite_spec("aquatics.neon.daily@1"))["data_ready"])

                # 5. Greenhouse partial compartments -> NOT ready until all required compartments present
                gh_train = _suite_episodes_by_dataset("greenhouse.control.climate@1", "train")
                gh_hold = _suite_episodes_by_dataset("greenhouse.control.climate@1", "holdout")
                _write_episode_dirs(data_root, "agc_cucumber_2018_v2", gh_train["agc_cucumber_2018_v2"][:1])
                _write_episode_dirs(data_root, "agc_tomato_2019_v2", gh_train["agc_tomato_2019_v2"][:1])
                self.assertFalse(_suite_entry(suite_spec("greenhouse.control.climate@1"))["train_data_ready"])

                for ds_id, eps in gh_train.items():
                    _write_episode_dirs(data_root, ds_id, eps)
                for ds_id, eps in gh_hold.items():
                    _write_episode_dirs(data_root, ds_id, eps)
                self.assertTrue(_suite_entry(suite_spec("greenhouse.control.climate@1"))["data_ready"])

    def test_lodo_holdout_missing_datasets_reported_on_4domain_and_5domain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            data_root = Path(env["ECOGYM_DATA_ROOT"])

            with patch.dict(os.environ, env, clear=False):
                # Populate all 4 training + in-domain holdout datasets for 4domain, omit LODO jena & usgs
                for side in ("train", "holdout"):
                    for ds_id, eps in _suite_episodes_by_dataset("ecology.world_model.4domain@1", side).items():
                        if ds_id in ("jena_wwtp_hourly", "usgs_river_hourly"):
                            continue
                        ds = dataset_spec(ds_id)
                        if ds.bundled_dir is not None:
                            continue
                        if "/" in ds.episodes:
                            _write_episode_dirs(data_root, ds_id, eps)
                        else:
                            target_dir = data_root / ds.path
                            target_dir.mkdir(parents=True, exist_ok=True)
                            (target_dir / "aquatics-targets.csv.gz").write_bytes(b"gz")

                s4 = _suite_entry(suite_spec("ecology.world_model.4domain@1"))
                self.assertTrue(s4["train_data_ready"])
                self.assertFalse(s4["holdout_data_ready"])
                self.assertFalse(s4["data_ready"])
                self.assertEqual(s4["train_missing_datasets"], [])
                self.assertEqual(s4["holdout_missing_datasets"], ["jena_wwtp_hourly", "usgs_river_hourly"])
                self.assertEqual(s4["missing_datasets"], ["jena_wwtp_hourly", "usgs_river_hourly"])

                # Add USGS stations needed by 4domain & 5domain; LODO bioreactor jena still missing
                usgs_eps = sorted(
                    set(_suite_episodes_by_dataset("ecology.world_model.4domain@1", "holdout").get(
                        "usgs_river_hourly", []
                    ))
                    | set(_suite_episodes_by_dataset("ecology.world_model.5domain@1", "train").get(
                        "usgs_river_hourly", []
                    ))
                    | set(_suite_episodes_by_dataset("ecology.world_model.5domain@1", "holdout").get(
                        "usgs_river_hourly", []
                    ))
                )
                _write_episode_dirs(data_root, "usgs_river_hourly", usgs_eps)
                s5 = _suite_entry(suite_spec("ecology.world_model.5domain@1"))
                self.assertTrue(s5["train_data_ready"])
                self.assertFalse(s5["holdout_data_ready"])
                self.assertFalse(s5["data_ready"])
                self.assertEqual(s5["holdout_missing_datasets"], ["jena_wwtp_hourly"])
                self.assertEqual(s5["missing_datasets"], ["jena_wwtp_hourly"])

                # Adding LODO bioreactor episode makes both 4domain and 5domain fully ready
                jena_eps = _suite_episodes_by_dataset("ecology.world_model.5domain@1", "holdout")["jena_wwtp_hourly"]
                _write_episode_dirs(data_root, "jena_wwtp_hourly", jena_eps)
                self.assertTrue(_suite_entry(suite_spec("ecology.world_model.4domain@1"))["data_ready"])
                self.assertTrue(_suite_entry(suite_spec("ecology.world_model.5domain@1"))["data_ready"])

    def test_start_evolution_refuses_unready_suite_with_http_400_and_clean_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            data_root = Path(env["ECOGYM_DATA_ROOT"])
            ledger_path = root / "ledger.sqlite3"

            with patch.dict(os.environ, env, clear=False):
                svc = Service(ledger_path)
                server = make_server(svc, "127.0.0.1", 0)
                base = f"http://127.0.0.1:{server.server_address[1]}"
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()

                def post_evo(body: dict) -> tuple[int, dict]:
                    req = urllib.request.Request(
                        f"{base}/api/evolutions",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Ecogym": "1"},
                        method="POST",
                    )
                    try:
                        with NO_PROXY.open(req, timeout=15) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as err:
                        return err.code, json.loads(err.read().decode("utf-8"))

                try:
                    # 1. Missing aquatics data -> HTTP 400 with exact fetch command, zero ledger writes
                    status, payload = post_evo({"suite": "aquatics.usgs.hourly@1"})
                    self.assertEqual(status, 400, payload)
                    self.assertIn("usgs_river_hourly", payload["error"])
                    self.assertIn("python -m ecogym.domains.aquatics.fetch", payload["error"])

                    # 2. Partial hydrology stations (only 2 of 8) -> ALSO refused with HTTP 400 + hydrology fetch cmd
                    hydro_train = _suite_episodes_by_dataset("hydrology.resopsus.control@1", "train")[
                        "resopsus_reservoir_daily"
                    ]
                    _write_episode_dirs(data_root, "resopsus_reservoir_daily", hydro_train[:2])
                    with self.assertRaises(ApiError) as caught:
                        svc.start_evolution({"suite": "hydrology.resopsus.control@1"})
                    self.assertEqual(caught.exception.status, 400)
                    self.assertIn("resopsus_reservoir_daily", str(caught.exception))
                    self.assertIn("python -m ecogym.domains.hydrology.fetch", str(caught.exception))

                    # Verify ledger has ZERO evolve_started entries (no polluted failed runs)
                    with Ledger(ledger_path) as ledger:
                        self.assertEqual(ledger.runs(first="evolve_started"), [])

                    # 3. Bundled ready suite passes readiness gate cleanly
                    class _FakeEvo:
                        def __init__(self, config, lp):
                            self.config = config
                            self.ledger_path = lp

                        def start(self, *, label=""):
                            return "evo:ready0001"

                    with (
                        patch("ecogym.evolution.Evolution", _FakeEvo),
                        patch.object(svc, "_launch"),
                    ):
                        ok_status, ok_body = post_evo({"suite": "microcosm.control.world_model@1"})
                    self.assertEqual(ok_status, 201, ok_body)
                    self.assertEqual(ok_body["run_id"], "evo:ready0001")
                finally:
                    server.shutdown()
                    server.server_close()
                    svc.close()

    def test_client_js_disables_start_button_and_shows_fetch_notice_on_unready_suite(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            with patch.dict(os.environ, env, clear=False):
                svc = Service(root / "ledger.sqlite3")
                try:
                    catalog = svc.catalog()
                finally:
                    svc.close()

            data_path = root / "catalog.json"
            js_path = root / "verify_readiness_ui.js"
            data_path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
            js_path.write_text(
                r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const catalog = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const src = fs.readFileSync(process.argv[3], "utf8");

let hookIdx = 0;
let states = [];
const resetHooks = () => { hookIdx = 0; states = []; };
const rerenderReset = () => { hookIdx = 0; };
const React = {
  Component: class {},
  Fragment: Symbol("Fragment"),
  createElement(type, props, ...children) {
    return { type, props: props || {}, children: children.flat(Infinity) };
  },
  useState(init) {
    const i = hookIdx++;
    if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
    return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
  },
  useEffect() {},
  useRef(v) { return { current: v }; },
  useMemo(fn) { return fn(); },
  useCallback(fn) { return fn; },
};
let loadedDef = null;
const storage = new Map();
const fetchCalls = [];
const sandbox = {
  window: { __ModuleLoader__: { load(def) { loadedDef = def; } }, location: { hash: "" } },
  document: { hidden: false, querySelector: () => ({}), addEventListener() {}, removeEventListener() {} },
  localStorage: {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  },
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    return { ok: true, status: 201, text: async () => '{"run_id":"evo:x"}' };
  },
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox; sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, TasksPage, SAVED }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const expand = (node) => {
  if (node == null || typeof node === "boolean" || typeof node === "string" || typeof node === "number") return node;
  if (Array.isArray(node)) return node.map(expand);
  if (typeof node.type === "function") return expand(node.type({ ...(node.props || {}), children: node.children }));
  return { ...node, children: (node.children || []).map(expand) };
};
const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  return (node.children || []).map(renderText).join(" ");
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
};

(async () => {
  // 1. Fresh install defaults to ready bundled microcosm @2 suite -> submit button ENABLED
  resetHooks();
  let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  let suiteSel = findAll(tree, (n) => n.type === "select" && n.props.name === "suite")[0];
  assert.strictEqual(suiteSel.props.value, "microcosm.control.world_model@2");
  let optgroups = findAll(suiteSel, (n) => n.type === "optgroup");
  assert.deepStrictEqual(
    optgroups.map((g) => g.props.label),
    ["综合总任务组（多领域联合进化）", "单领域任务组（一域一组）"]
  );
  const findSubmitBtn = (t) => findAll(
    t,
    (n) => n.type === "button" && n.props["data-variant"] === "primary"
      && (renderText(n).includes("开始进化") || renderText(n).includes("需先拉取数据"))
  )[0];
  let primaryBtn = findSubmitBtn(tree);
  assert(primaryBtn && !primaryBtn.props.disabled, "Expected primary start button enabled on ready suite");
  assert.strictEqual(renderText(primaryBtn).trim(), "开始进化");

  // 2. Switch to unready 5-domain suite -> submit button DISABLED, inline notice + exact fetch commands shown
  suiteSel.props.onChange({ target: { value: "ecology.world_model.5domain@1" } });
  rerenderReset();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  primaryBtn = findSubmitBtn(tree);
  assert(primaryBtn && primaryBtn.props.disabled === true, "Expected primary start button disabled on unready suite");
  assert.strictEqual(renderText(primaryBtn).trim(), "需先拉取数据");
  const txt = renderText(tree);
  assert(txt.includes("暂不可启动"), txt);
  assert(txt.includes("python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs"), txt);
  assert(txt.includes("python -m ecogym.domains.hydrology.fetch"), txt);
  assert(txt.includes("python -m ecogym.domains.bioreactor.fetch"), txt);

  // Attempting form submit on unready suite must NOT issue POST /api/evolutions
  await tree.props.onSubmit({ preventDefault: () => {} });
  assert.strictEqual(fetchCalls.length, 0, "Submit on unready suite must not call fetch");

  // 3. Full-data catalog (all suites ready) defaults to non-legacy ecology.control.cross_domain@2,
  //    keeps legacy optgroup collapsed, and places @2 suites prominently with clean display labels
  const allReadyCatalog = {
    ...catalog,
    suites: catalog.suites.map((s) => ({
      ...s,
      data_ready: true,
      train_data_ready: true,
      holdout_data_ready: true,
      missing_datasets: [],
      train_missing_datasets: [],
      holdout_missing_datasets: [],
    })),
  };
  resetHooks();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: allReadyCatalog }));
  suiteSel = findAll(tree, (n) => n.type === "select" && n.props.name === "suite")[0];
  assert.strictEqual(suiteSel.props.value, "ecology.control.cross_domain@2");
  optgroups = findAll(suiteSel, (n) => n.type === "optgroup");
  assert.deepStrictEqual(
    optgroups.map((g) => g.props.label),
    ["综合总任务组（多领域联合进化）", "单领域任务组（一域一组）"]
  );
  const multiOpts = findAll(optgroups[0], (n) => n.type === "option");
  const singleOpts = findAll(optgroups[1], (n) => n.type === "option");
  assert.strictEqual(multiOpts[0].props.value, "ecology.control.cross_domain@2");
  assert(renderText(multiOpts[0]).includes("@2 物理孔隔离"), renderText(multiOpts[0]));
  assert.strictEqual(singleOpts[1].props.value, "microcosm.control.world_model@2");
  assert(renderText(singleOpts[1]).includes("@2 物理孔隔离"), renderText(singleOpts[1]));
  process.exit(0);
})();
""",
                encoding="utf-8",
            )
            done = subprocess.run([node, str(js_path), str(data_path), str(CLIENT_JS)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")


if __name__ == "__main__":
    unittest.main()
