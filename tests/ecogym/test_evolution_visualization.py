"""Tests for evolution progress visualization, bottleneck diagnostics, and service episode enrichment."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from ecogym.evaluation.suite import adjusted_confidence, signed_rank_critical
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import EvolveConfig
from ecogym.evolution.relay import effective_relay_finalists
from ecogym.kernel.ledger import Ledger
from ecogym.service import Service

ROOT = Path(__file__).resolve().parents[2]
CLIENT_JS = ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
AUDIT_LEDGER = ROOT / ".runtime" / "audit-20261107" / "ledger.snapshot.sqlite3"


def _run_client_vm(js_body: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a Node.js VM harness against client.js exposing visualization and form helpers."""

    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node not available on PATH")
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const payload = JSON.parse(fs.readFileSync(0, "utf8") || "{}");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
let states = [];
let stateIdx = 0;
let refs = [];
let refIdx = 0;
const resetHooks = () => { states = []; stateIdx = 0; refs = []; refIdx = 0; };
const rerenderReset = () => { stateIdx = 0; refIdx = 0; };
const React = {
  Fragment: Symbol("Fragment"),
  Component: class {},
  createElement: (type, props, ...children) => ({
    type,
    props: props || {},
    children: children.flat(Infinity),
  }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in states)) states[idx] = typeof init === "function" ? init() : init;
    return [
      states[idx],
      (v) => { states[idx] = typeof v === "function" ? v(states[idx]) : v; },
    ];
  },
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in refs)) refs[idx] = { current: v };
    return refs[idx];
  },
  useCallback: (fn) => fn,
};
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: {
    hidden: false,
    createElement: () => ({
      style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "",
    }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URL, URLSearchParams,
  fetch: async () => ({
    ok: true,
    status: 200,
    headers: { get: () => "application/json" },
    json: async () => ({}),
    text: async () => "{}",
  }),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp,
  Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { signedRankCritical, effectiveRelayFinalists, rankCritical, designText, "
    + "classifyCandidate, relayStagePoints, evolutionAnalytics, ScoreChart, TaskEvolutionMatrix, "
    + "EpisodeTrajectoryChart, ScoreCard, Scoreboard, EpisodeGrid, runFacts, ConfigCard, "
    + "NewEvolutionForm, LiveCard, RelayStagesStep, LiveIntraGenPanel, "
    + "filterRoundEpisodes, liveRoundSummary, SAVED }; "
    + "return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const expand = (node) => {
  if (node == null || typeof node === "boolean") return null;
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(expand).filter((x) => x !== null);
  if (typeof node.type === "function") {
    return expand(node.type({ ...(node.props || {}), children: node.children }));
  }
  return {
    type: typeof node.type === "symbol" ? "Fragment" : node.type,
    props: node.props || {},
    children: (node.children || []).map(expand).filter((x) => x !== null),
  };
};
const renderText = (node) => {
  if (node == null) return "";
  if (typeof node === "string") return node;
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  return (node.children || []).map(renderText).join(" ");
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node === "string") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
};
const SVG_COORD_ATTRS = [
  "d", "points", "viewBox", "x", "y", "x1", "x2", "y1", "y2", "cx", "cy", "r", "width", "height",
];
const assertNoBadSvgCoords = (tree, label) => {
  const svgs = findAll(tree, (n) => n.type === "svg");
  for (const svg of svgs) {
    const nodes = findAll(svg, () => true);
    for (const el of nodes) {
      for (const [k, v] of Object.entries(el.props || {})) {
        if (typeof v === "number") {
          assert(Number.isFinite(v), `${label}: non-finite numeric SVG attr ${el.type}.${k}=${v}`);
        } else if (typeof v === "string" && SVG_COORD_ATTRS.includes(k)) {
          assert(
            !/\bNaN\b|\bInfinity\b|\bundefined\b/.test(v),
            `${label}: invalid SVG attr ${el.type}.${k}=${v}`
          );
        }
      }
    }
  }
};
const assertNoScoreChartCollisions = (svg, label) => {
  const clipMarks = findAll(
    svg,
    (n) => n.type === "text" && n.props?.className === "clip-mark",
  ).map((n) => ({ text: renderText(n).trim(), x: Number(n.props.x), y: Number(n.props.y) }));
  const candGroups = findAll(svg, (n) => n.type === "g" && n.props?.className === "cand");
  const allLines = [];
  for (const g of candGroups) {
    const ts = findAll(g, (n) => n.type === "text" && n.props?.className !== "clip-mark");
    for (const t of ts) {
      allLines.push({ text: renderText(t).trim(), x: Number(t.props.x), y: Number(t.props.y) });
    }
  }
  for (const l of allLines) {
    assert(l.y <= 260, `${label}: X-axis collision: ${JSON.stringify(l)}`);
    for (const cm of clipMarks) {
      const hitClip = Math.abs(l.x - cm.x) < 28 && Math.abs(l.y - cm.y) < 12;
      assert(
        !hitClip,
        `${label}: clip-mark collision ${l.text}@(${l.x},${l.y}) vs ${cm.text}@(${cm.x},${cm.y})`
      );
    }
  }
  for (let i = 0; i < allLines.length; i++) {
    for (let j = i + 1; j < allLines.length; j++) {
      if (allLines[i].x === allLines[j].x) continue;
      const hit = Math.abs(allLines[i].x - allLines[j].x) < 26
        && Math.abs(allLines[i].y - allLines[j].y) < 12;
      assert(
        !hit,
        `${label}: label collision ${allLines[i].text} vs ${allLines[j].text}`
      );
    }
  }
};
const result = (function() {
""" + js_body + r"""
})();
process.stdout.write(JSON.stringify(result ?? { ok: true }));
"""
    proc = subprocess.run(
        [node, "-e", harness, str(CLIENT_JS)],
        input=json.dumps(payload or {}),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node VM failed (rc={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return json.loads(proc.stdout)


def _screenshot_like_view() -> dict[str, Any]:
    """Synthetic reconstruction matching 8-task signed_rank, k=4, g1a..g1d, g2a..g2d."""

    tasks = [f"greenhouse.agc2018.cucumber.climate@1:T{i}" for i in range(4)] + [
        f"greenhouse.agc2019.tomato.climate@1:T{i}" for i in range(4, 8)
    ]

    def make_decision(
        deltas: list[float],
        inc_base: float,
        reason: str,
        basis: str = "tasks_signed_rank",
    ) -> dict[str, Any]:
        # k=4 on N=8 -> c=0 -> Walsh interval is [min(deltas), max(deltas)]
        return {
            "adopted": False,
            "basis": basis,
            "confidence": 0.9875,
            "task_confidence": 0.95,
            "delta": sum(deltas) / len(deltas),
            "interval": [min(deltas), max(deltas)],
            "reason": reason,
            "tasks": [
                {
                    "task": t,
                    "candidate": inc_base + d,
                    "incumbent": inc_base,
                    "delta": d,
                    "interval": [d - 0.01, d + 0.01],
                    "replicates": [2, 2],
                    "passed": True,
                    "reason": "better" if d > 0 else "within_uncertainty",
                }
                for t, d in zip(tasks, deltas, strict=True)
            ],
            "cells": {},
        }

    def make_eps(
        gen: int,
        inc_base: float,
        cand_deltas: dict[str, list[float]],
    ) -> list[dict[str, Any]]:
        eps = []
        for idx, t in enumerate(tasks):
            for rep in range(2):
                jitter = 0.015 if rep == 0 else -0.015
                eps.append({
                    "episode": f"ep:g{gen}-inc-{idx}-{rep}",
                    "task": t,
                    "harness": "seeddigest000000",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": rep,
                    "status": "finished",
                    "score": inc_base + jitter,
                    "score_status": "ok",
                    "scored_start": rep == 0,
                    "started_at": f"2026-12-06T0{gen}:0{idx}:0{rep}Z",
                    "best_local": inc_base + 0.03,
                    "seconds": 300,
                    "tokens": 200000,
                })
        for cname, deltas in cand_deltas.items():
            for idx, (t, d) in enumerate(zip(tasks, deltas, strict=True)):
                for rep in range(2):
                    jitter = 0.012 if rep == 0 else -0.012
                    is_to = cname == "d" and idx == 0 and rep == 1
                    eps.append({
                        "episode": f"ep:g{gen}-{cname}-{idx}-{rep}",
                        "task": t,
                        "harness": f"cand-{gen}-{cname}-digest",
                        "role": "candidate",
                        "candidate": cname,
                        "replicate": rep,
                        "status": "timeout" if is_to else "finished",
                        "score": inc_base + d + jitter,
                        "score_status": "ok",
                        "scored_start": False,
                        "started_at": f"2026-12-06T0{gen}:1{idx}:0{rep}Z",
                        "best_local": inc_base + d + 0.02,
                        "seconds": 600,
                        "tokens": 350000,
                    })
        return eps

    g1_deltas = {
        "a": [0.055, 0.030, 0.028, 0.022, 0.020, 0.018, 0.013, -0.018],  # mean +0.021, 7/8 better
        "b": [-0.090, -0.020, -0.015, -0.010, -0.005, 0.002, 0.005, 0.032],  # mean -0.0126
        "c": [-0.062, -0.010, -0.002, 0.000, 0.005, 0.012, 0.015, 0.044],  # mean +0.00025
        "d": [-0.146, -0.100, -0.080, -0.060, -0.050, -0.030, -0.020, 0.064],  # mean -0.05275
    }
    g2_deltas = {
        "a": [0.099, 0.035, 0.022, 0.018, 0.012, 0.008, 0.003, -0.011],  # mean +0.02325, 7/8 better
        "b": [-0.053, -0.012, -0.006, -0.004, 0.002, 0.006, 0.010, 0.066],  # branched from g1a
        "c": [-0.030, -0.010, -0.002, 0.005, 0.008, 0.010, 0.015, 0.075],  # mean +0.008875
        "d": [0.084, 0.030, 0.024, 0.018, 0.015, 0.012, 0.008, -0.015],  # mean +0.022, 7/8 better
    }
    return {
        "run_id": "evo:bf0c6c988b25",
        "status": "running",
        "active": False,
        "seed": {"digest": "seeddigest000000", "name": "seed"},
        "incumbent": "seeddigest000000",
        "adoptions": [],
        "ancestry": [],
        "config": {"generations": 6, "candidates": 4, "repeats": 2, "relay_stages": 1},
        "suite": {
            "id": "greenhouse.wide.climate@2",
            "title": "温室气候",
            "train": tasks,
            "holdout_tasks": 2,
        },
        "gates": {"test": "signed_rank", "min_delta": 0.005, "confidence": 0.95, "task_cap": 0.03},
        "task_references": {t: {"expert": 0.139, "naive": 0.0} for t in tasks},
        "rounds": [
            {
                "generation": 0,
                "incumbent": "seeddigest000000",
                "incumbent_after": "seeddigest000000",
                "finished": True,
                "adopted": None,
                "candidates": [],
                "episodes": make_eps(0, 0.130, {}),  # drifts vs gen 2 (0.151)
                "relay_stages": [],
            },
            {
                "generation": 1,
                "incumbent": "seeddigest000000",
                "incumbent_after": "seeddigest000000",
                "finished": True,
                "adopted": None,
                "candidates": [
                    {
                        "name": k,
                        "digest": f"cand-1-{k}-digest",
                        "status": "not_adopted",
                        "summary": f"gen1 cand {k}",
                        "decision": make_decision(
                            d,
                            0.146,
                            "interval_crosses_zero"
                            if sum(d) / len(d) > 0.005
                            else "below_practical_delta",
                        ),
                    }
                    for k, d in g1_deltas.items()
                ],
                "episodes": make_eps(1, 0.146, g1_deltas),
                "relay_stages": [],
            },
            {
                "generation": 2,
                "incumbent": "seeddigest000000",
                "incumbent_after": "seeddigest000000",
                "finished": True,
                "adopted": None,
                "candidates": [
                    {
                        "name": k,
                        "digest": f"cand-2-{k}-digest",
                        "base": {"digest": "cand-1-a-digest", "label": "g1a"} if k == "b" else None,
                        "status": "not_adopted",
                        "summary": f"gen2 cand {k}",
                        "decision": make_decision(
                            d,
                            0.151,
                            "interval_crosses_zero"
                            if sum(d) / len(d) > 0.005
                            else "below_practical_delta",
                        ),
                    }
                    for k, d in g2_deltas.items()
                ],
                "episodes": make_eps(2, 0.151, g2_deltas),
                "relay_stages": [],
            },
        ],
    }


def _paused_relay_view(negative_only: bool = False) -> dict[str, Any]:
    """Synthetic paused relay run matching evo-51e9a76935a2-paused (no settled final-gate yet)."""

    tasks = [f"greenhouse.agc2018.cucumber.climate@1:T{i}" for i in range(4)] + [
        f"greenhouse.agc2019.tomato.climate@1:T{i}" for i in range(4, 8)
    ]
    g0_eps = [
        {
            "episode": f"ep:g0-inc-{i}-{rep}",
            "task": t,
            "harness": "seeddigest51e9",
            "role": "incumbent",
            "candidate": None,
            "replicate": rep,
            "status": "finished",
            "score": 0.121677 + (0.01 if rep == 0 else -0.01),
            "score_status": "ok",
            "scored_start": True,
        }
        for i, t in enumerate(tasks)
        for rep in range(2)
    ]
    if negative_only:
        s1_ranking = [
            {
                "name": "r1a", "label": "g1r1a", "digest": "rel-51-1a",
                "paired": 4, "better": 1, "mean_delta": -0.010, "mean_score": 0.112,
                "task_deltas": [
                    {"task": t, "delta": d, "candidate": 0.122 + d, "incumbent": 0.122}
                    for t, d in zip(tasks[:4], [0.005, -0.010, -0.015, -0.020], strict=True)
                ],
            },
            {
                "name": "r1b", "label": "g1r1b", "digest": "rel-51-1b",
                "paired": 4, "better": 0, "mean_delta": -0.030, "mean_score": 0.092,
                "task_deltas": [
                    {"task": t, "delta": -0.030, "candidate": 0.092, "incumbent": 0.122}
                    for t in tasks[:4]
                ],
            },
        ]
        relay_stages = [
            {
                "stage": 1, "total_stages": 2, "finished": True, "tasks": tasks[:4],
                "candidates": [
                    {"name": "r1a", "digest": "rel-51-1a"},
                    {"name": "r1b", "digest": "rel-51-1b"},
                ],
                "ranking": s1_ranking,
                "leader": {"advanced": False, "name": "r1a", "label": "g1r1a"},
                "episodes": [],
            },
        ]
    else:
        relay_stages = [
            {
                "stage": 1, "total_stages": 2, "finished": True, "tasks": tasks[:4],
                "candidates": [
                    {"name": "r1b", "digest": "rel-51-1b"},
                    {"name": "r1d", "digest": "rel-51-1d"},
                    {"name": "r1c", "digest": "rel-51-1c"},
                ],
                "ranking": [
                    {
                        "name": "r1b", "label": "g1r1b", "digest": "rel-51-1b",
                        "paired": 4, "better": 4, "mean_delta": 0.075, "mean_score": 0.163,
                        "task_deltas": [
                            {"task": t, "delta": d, "candidate": 0.088 + d, "incumbent": 0.088}
                            for t, d in zip(tasks[:4], [0.090, 0.080, 0.070, 0.060], strict=True)
                        ],
                    },
                    {
                        "name": "r1d", "label": "g1r1d", "digest": "rel-51-1d",
                        "paired": 4, "better": 4, "mean_delta": 0.0669, "mean_score": 0.155,
                        "task_deltas": [
                            {"task": t, "delta": d, "candidate": 0.088 + d, "incumbent": 0.088}
                            for t, d in zip(tasks[:4], [0.120, 0.070, 0.048, 0.0296], strict=True)
                        ],
                    },
                    {
                        "name": "r1c", "label": "g1r1c", "digest": "rel-51-1c",
                        "paired": 4, "better": 2, "mean_delta": 0.0306, "mean_score": 0.119,
                        "task_deltas": [
                            {"task": t, "delta": d, "candidate": 0.088 + d, "incumbent": 0.088}
                            for t, d in zip(tasks[:4], [0.160, 0.090, -0.055, -0.0726], strict=True)
                        ],
                    },
                ],
                "leader": {
                    "advanced": True, "name": "r1b", "label": "g1r1b", "digest": "rel-51-1b",
                    "mean_delta": 0.075, "better": 4, "paired": 4,
                },
                "episodes": [],
            },
            {
                "stage": 2, "total_stages": 2, "finished": True, "tasks": tasks[4:],
                "candidates": [
                    {"name": "r2_lead", "digest": "rel-51-1b", "carried_leader": True},
                    {"name": "r2d", "digest": "rel-51-2d"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g1r1b", "digest": "rel-51-1b",
                        "paired": 4, "better": 4, "mean_delta": 0.0396, "mean_score": 0.195,
                        "task_deltas": [
                            {"task": t, "delta": d, "candidate": 0.155 + d, "incumbent": 0.155}
                            for t, d in zip(tasks[4:], [0.050, 0.042, 0.036, 0.0304], strict=True)
                        ],
                    },
                    {
                        "name": "r2d", "label": "g1r2d", "digest": "rel-51-2d",
                        "paired": 4, "better": 4, "mean_delta": 0.0521, "mean_score": 0.207,
                        "task_deltas": [
                            {"task": t, "delta": d, "candidate": 0.155 + d, "incumbent": 0.155}
                            for t, d in zip(tasks[4:], [0.060, 0.055, 0.048, 0.0454], strict=True)
                        ],
                    },
                ],
                "leader": {
                    "advanced": True, "name": "r2d", "label": "g1r2d", "digest": "rel-51-2d",
                    "mean_delta": 0.0521, "better": 4, "paired": 4,
                },
                "episodes": [],
            },
        ]
    return {
        "run_id": "evo:51e9a76935a2",
        "status": "stopped",
        "active": False,
        "seed": {"digest": "seeddigest51e9", "name": "seed"},
        "incumbent": "seeddigest51e9",
        "adoptions": [],
        "ancestry": [],
        "config": {
            "generations": 10,
            "candidates": 4,
            "repeats": 2,
            "relay_stages": 2,
            "evolver_minutes": 70,
        },
        "suite": {
            "id": "greenhouse.wide.climate@2",
            "title": "温室气候",
            "train": tasks,
            "holdout_tasks": 2,
        },
        "gates": {"test": "signed_rank", "min_delta": 0.005, "confidence": 0.95, "task_cap": 0.03},
        "task_references": {t: {"expert": 0.139, "naive": 0.0} for t in tasks},
        "rounds": [
            {
                "generation": 0,
                "incumbent": "seeddigest51e9",
                "incumbent_after": "seeddigest51e9",
                "finished": True,
                "adopted": None,
                "candidates": [],
                "episodes": g0_eps,
                "relay_stages": [],
            },
            {
                "generation": 1,
                "incumbent": "seeddigest51e9",
                "incumbent_after": None,
                "finished": False,
                "adopted": None,
                "candidates": [
                    {"name": "a", "digest": "rel-51-1b", "status": "proposed"},
                    {"name": "b", "digest": "rel-51-2d", "status": "proposed"},
                ],
                "episodes": [],
                "relay_stages": relay_stages,
            },
        ],
    }


class EvolutionVisualizationTests(unittest.TestCase):
    def test_js_signed_rank_critical_matches_python_exactly(self) -> None:
        cases = []
        for n in range(1, 16):
            for conf in (0.90, 0.95, 0.99):
                for k in range(1, 7):
                    tail = (1.0 - adjusted_confidence(conf, k)) / 2.0
                    cases.append({"n": n, "tail": tail, "expected": signed_rank_critical(n, tail)})
        cases.extend([
            {"n": 0, "tail": 0.025, "expected": -1},
            {"n": -3, "tail": 0.025, "expected": -1},
            {"n": 8, "tail": 0.0, "expected": -1},
            {"n": 25, "tail": 0.025, "expected": -1},
        ])
        out = _run_client_vm(
            r"""
            for (const c of payload.cases) {
              const got = exp.signedRankCritical(c.n, c.tail);
              assert.strictEqual(
                got,
                c.expected,
                `mismatch for n=${c.n} tail=${c.tail}: got=${got} exp=${c.expected}`
              );
            }
            return { checked: payload.cases.length };
            """,
            {"cases": cases},
        )
        self.assertEqual(out["checked"], len(cases))

    def test_js_effective_relay_finalists_matches_python_exactly(self) -> None:
        cases = []
        for n in range(1, 16):
            for test in ("signed_rank", "t"):
                for conf in (0.90, 0.95, 0.99):
                    for k in range(1, 7):
                        expected = effective_relay_finalists(
                            k, tasks=n, test=test, confidence=conf
                        )
                        cases.append({
                            "k": k, "n": n, "test": test, "conf": conf, "expected": expected,
                        })
        out = _run_client_vm(
            r"""
            for (const c of payload.cases) {
              const got = exp.effectiveRelayFinalists(c.k, {
                tasks: c.n,
                test: c.test,
                confidence: c.conf,
              });
              assert.strictEqual(
                got,
                c.expected,
                `mismatch k=${c.k} n=${c.n} test=${c.test} conf=${c.conf}: got=${got} exp=${c.expected}`
              );
            }
            return { checked: payload.cases.length };
            """,
            {"cases": cases},
        )
        self.assertEqual(out["checked"], len(cases))

    def test_screenshot_scenario_score_card_all_views_zoom_and_diagnosis(self) -> None:
        view = _screenshot_like_view()
        catalog = {
            "tasks": [
                {
                    "id": "greenhouse.agc2018.cucumber.climate@1",
                    "dataset": "agc2018",
                    "episodes": ["AiCU"],
                },
                {
                    "id": "greenhouse.agc2019.tomato.climate@1",
                    "dataset": "agc2019",
                    "episodes": ["AICU"],
                },
            ],
        }
        out = _run_client_vm(
            r"""
            const { view, catalog } = payload;
            const picked = [];
            const navigated = [];
            // Under one-sided signed_rank at 95%, N=8 k=4 gives c=2 (no cliff); at 97.5% (historical 2-sided 95%
            // equivalent tail=0.025/4=0.00625), k=4 hits the c=0 Bonferroni cliff.
            const oneSidedAnalytics = exp.evolutionAnalytics(view, catalog, null);
            assert.strictEqual(oneSidedAnalytics.srCritical, 2, "one-sided k=4 on N=8 95% must yield c=2");
            const cliffView = { ...view, gates: { ...view.gates, confidence: 0.975 } };
            const analytics = exp.evolutionAnalytics(cliffView, catalog, null);
            assert.strictEqual(analytics.srCritical, 0, "k=4 on N=8 at tail=0.00625 signed_rank must yield c=0");
            assert.strictEqual(analytics.frontier.length, 2);
            assert.strictEqual(analytics.frontier[0].label, "g1a");
            assert.strictEqual(analytics.frontier[1].label, "g2a");
            const diagKinds = analytics.diagnostics.map((d) => d.kind);
            assert(diagKinds.includes("bonferroni_cliff"), `Missing bonferroni_cliff: ${diagKinds}`);
            assert(diagKinds.includes("replicate_noise"), `Missing replicate_noise: ${diagKinds}`);
            assert(diagKinds.includes("incumbent_drift"), `Missing incumbent_drift: ${diagKinds}`);

            const props = {
              view: cliffView,
              catalog,
              onPick: (p) => picked.push(p),
              go: (g) => navigated.push(g),
              liveInfo: null,
            };

            // 1. Render default ScoreCard (generations tab, full zoom)
            resetHooks();
            let tree = expand(exp.ScoreCard(props));
            assertNoBadSvgCoords(tree, "generations-full");
            const fullText = renderText(tree);
            assert(fullText.includes("Bonferroni 悬崖"), fullText);
            assert(fullText.includes("g2a"), fullText);
            assert(
              findAll(tree, (n) => n.type === "path" && n.props?.className === "frontier").length
                === 1,
              "Missing frontier path",
            );
            assert(
              findAll(tree, (n) => n.type === "path" && n.props?.className === "base-link").length
                === 1,
              "Missing archive branch g1a->g2b",
            );
            assert(
              findAll(tree, (n) => n.type === "line" && n.props?.className === "gate-band").length
                >= 2,
              "Missing practical gate band",
            );
            assert(
              findAll(
                tree,
                (n) => n.type === "polygon" && n.props?.className === "inc-round",
              ).length >= 1,
              "Missing contemporary incumbent drift marker",
            );
            const chartSvg = findAll(tree, (n) => n.type === "svg" && n.props?.role === "img")[0];
            assert(chartSvg, "Missing main chart svg");
            assertNoScoreChartCollisions(chartSvg, "generations-full");
            const promisingCount = findAll(
              chartSvg,
              (n) => n.props?.className === "cand" && n.props?.["data-side"] === "promising",
            ).length;
            assert(promisingCount >= 3, "Expected promising classification for g1a, g2a, g2d");

            // 2. Switch to focus zoom: g1d extreme bottom tail (-0.146) clipped cleanly
            const focusBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).includes("聚焦均值"),
            )[0];
            assert(focusBtn, "Expected focus zoom toggle button");
            focusBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.ScoreCard(props));
            assertNoBadSvgCoords(tree, "generations-focus");
            const focusSvg = findAll(tree, (n) => n.type === "svg" && n.props?.role === "img")[0];
            assertNoScoreChartCollisions(focusSvg, "generations-focus");
            assert(
              findAll(tree, (n) => n.props?.className === "clip-mark").length >= 1,
              "Expected clip chevron when outlier whisker clipped",
            );

            // 3. Switch to TaskEvolutionMatrix tab
            const taskTab = findAll(
              tree,
              (n) => n.type === "button" && renderText(n) === "逐任务热图",
            )[0];
            assert(taskTab, "Expected 逐任务热图 tab");
            taskTab.props.onClick();
            rerenderReset();
            tree = expand(exp.ScoreCard(props));
            const blockers = findAll(
              tree,
              (n) => String(n.props?.className || "").includes("eg-heat-block"),
            );
            assert(blockers.length >= 3, `Expected blocking task highlight cells, got ${blockers.length}`);
            const colBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n) === "g2a",
            )[0];
            assert(colBtn, "Expected clickable g2a column header");
            colBtn.props.onClick();
            assert.strictEqual(picked[0].generation, 2);
            assert.strictEqual(picked[0].name, "a");

            // 4. Switch to EpisodeTrajectoryChart tab & test single-task filter + episode click
            const epTab = findAll(
              tree,
              (n) => n.type === "button" && renderText(n) === "回合轨迹",
            )[0];
            assert(epTab, "Expected 回合轨迹 tab");
            epTab.props.onClick();
            rerenderReset();
            tree = expand(exp.ScoreCard(props));
            assertNoBadSvgCoords(tree, "episodes-all");
            const epDots = findAll(tree, (n) => n.props?.className === "ep-dot");
            assert(epDots.length > 80, `Expected all scored episodes plotted, got ${epDots.length}`);
            assert(
              findAll(tree, (n) => n.props?.className === "ep-dot" && n.type === "rect").length > 0,
              "Expected square template dots",
            );
            assert(
              findAll(tree, (n) => n.props?.className === "ep-dot" && n.type === "circle").length
                > 0,
              "Expected circle own-code dots",
            );
            assert(findAll(tree, (n) => n.props?.className === "ep-inc-line").length === 1);
            assert(findAll(tree, (n) => n.props?.className === "ep-best-line").length === 1);
            epDots[0].props.onClick();
            assert.strictEqual(navigated[0].page, "episode");

            // Filter to a single task
            const select = findAll(tree, (n) => n.type === "select")[0];
            assert(select, "Expected task filter select");
            select.props.onChange({ target: { value: view.suite.train[7] } });
            rerenderReset();
            tree = expand(exp.ScoreCard({
              view, catalog, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            assertNoBadSvgCoords(tree, "episodes-single-task");
            const filteredDots = findAll(tree, (n) => n.props?.className === "ep-dot");
            assert.strictEqual(
              filteredDots.length,
              22,
              `Expected 22 episodes for T7 (2+10+10), got ${filteredDots.length}`,
            );

            return {
              diagKinds,
              blockers: blockers.length,
              epDots: epDots.length,
              filteredDots: filteredDots.length,
            };
            """,
            {"view": view, "catalog": catalog},
        )
        self.assertIn("bonferroni_cliff", out["diagKinds"])
        self.assertGreaterEqual(out["blockers"], 3)

    def test_completed_relay_stages_preserved_and_task_delta_averaging(self) -> None:
        view = _screenshot_like_view()
        view["config"]["candidates"] = 1
        view["config"]["relay_stages"] = 2
        t0, t1 = view["suite"]["train"][0], view["suite"]["train"][1]
        r1 = view["rounds"][1]
        r1["candidates"] = [r1["candidates"][0]]
        r1["candidates"][0]["relay_origin"] = {
            "stage": 2, "name": "r2a", "label": "g1r2a", "mean_delta": 0.021,
        }
        r1["relay_stages"] = [
            {
                "stage": 1, "total_stages": 2, "finished": True, "tasks": [t0, t1],
                "candidates": [{"name": "r1a", "digest": "rel-1a", "summary": "stage1"}],
                "ranking": [{
                    "name": "r1a", "label": "g1r1a", "digest": "rel-1a",
                    "paired": 2, "mean_delta": 0.010, "mean_score": 0.160,
                    "task_deltas": [
                        {"task": t0, "delta": 0.010, "candidate": 0.160, "incumbent": 0.150},
                        {"task": t1, "delta": 0.010, "candidate": 0.160, "incumbent": 0.150},
                    ],
                }],
                "leader": {"advanced": True, "name": "r1a", "label": "g1r1a", "digest": "rel-1a"},
                "episodes": [],
            },
            {
                "stage": 2, "total_stages": 2, "finished": True, "tasks": [t0],
                "candidates": [
                    {"name": "r2_lead", "digest": "rel-1a", "carried_leader": True},
                    {"name": "r2a", "digest": "cand-1-a-digest", "summary": "stage2 winner"},
                ],
                "ranking": [
                    # Cross-checked rel-1a on t0 with delta 0.030 -> averaged with 0.010 => 0.020!
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "rel-1a",
                        "paired": 1, "mean_delta": 0.030, "mean_score": 0.180,
                        "task_deltas": [
                            {"task": t0, "delta": 0.030, "candidate": 0.180, "incumbent": 0.150},
                        ],
                    },
                    # No task_deltas -> must fall back to mean_delta (0.022), NOT 0!
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "cand-1-a-digest",
                        "paired": 2, "mean_delta": 0.022, "mean_score": 0.172,
                        "task_deltas": [],
                    },
                ],
                "leader": {
                    "advanced": True, "name": "r2a", "label": "g1r2a", "digest": "cand-1-a-digest",
                },
                "episodes": [],
            },
        ]
        out = _run_client_vm(
            r"""
            const { view } = payload;
            const pts = exp.relayStagePoints(view.rounds[1], 0.150);
            const r1a = pts.find((p) => p.candidate.digest === "rel-1a");
            const r2a = pts.find((p) => p.candidate.name === "r2a");
            // t0 averaged (0.010 + 0.030)/2 = 0.020, t1 = 0.010 -> mean = 0.015
            assert(
              Math.abs(r1a.decision.delta - 0.015) < 1e-6,
              `Expected averaged delta 0.015, got ${r1a.decision.delta}`,
            );
            // r2a had empty task_deltas -> must fallback to mean_delta=0.022
            assert(
              Math.abs(r2a.decision.delta - 0.022) < 1e-6,
              `Expected fallback delta 0.022, got ${r2a.decision.delta}`,
            );

            // Settled round keeps relay points when showRelay=true and hides when false
            const withRelay = expand(exp.ScoreChart({
              view, catalog: {}, onPick: () => {}, liveInfo: null, showRelay: true,
            }));
            assertNoBadSvgCoords(withRelay, "with-relay");
            assertNoScoreChartCollisions(withRelay, "with-relay");
            const relayNodes = findAll(withRelay, (n) => n.props?.["data-relay"] === "true");
            const relayLinks = findAll(withRelay, (n) => n.props?.className === "relay-link");
            assert.strictEqual(
              relayNodes.length, 2, `Expected 2 relay nodes, got ${relayNodes.length}`
            );
            assert(relayLinks.length >= 2, `Expected relay links, got ${relayLinks.length}`);

            const withoutRelay = expand(exp.ScoreChart({
              view, catalog: {}, onPick: () => {}, liveInfo: null, showRelay: false,
            }));
            assertNoBadSvgCoords(withoutRelay, "without-relay");
            assert.strictEqual(
              findAll(withoutRelay, (n) => n.props?.["data-relay"] === "true").length,
              0,
            );
            return {
              r1aDelta: r1a.decision.delta,
              r2aDelta: r2a.decision.delta,
              relayNodes: relayNodes.length,
            };
            """,
            {"view": view},
        )
        self.assertAlmostEqual(out["r1aDelta"], 0.015, places=5)
        self.assertAlmostEqual(out["r2aDelta"], 0.022, places=5)

    def test_real_audit_ledger_runs_render_cleanly_across_all_views(self) -> None:
        if not AUDIT_LEDGER.is_file():
            self.skipTest("audit snapshot ledger not present")
        views = {}
        run_ids = ("evo:f66f49531b52", "evo:0f0d4068b8b1", "evo:23336384a1aa", "evo:7fa21a9920cd")
        with Ledger(AUDIT_LEDGER) as ledger:
            for run_id in run_ids:
                evs = ledger.events(run_id)
                if evs:
                    views[run_id] = fold(evs)
        self.assertTrue(views, "Expected at least one real evolution run from audit snapshot")
        out = _run_client_vm(
            r"""
            const summary = {};
            for (const [runId, view] of Object.entries(payload.views)) {
              const analytics = exp.evolutionAnalytics(view, {}, null);
              // Legacy 0.3 episodes have no scored_start -> must NOT be misclassified as own!
              assert.strictEqual(
                analytics.episodeStats.ownCount,
                0,
                `${runId}: legacy undefined scored_start misclassified as own`,
              );

              resetHooks();
              const tGen = expand(exp.ScoreCard({
                view, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
              }));
              assertNoBadSvgCoords(tGen, `${runId}-gen`);

              const tFocus = expand(exp.ScoreChart({
                view, catalog: {}, onPick: () => {}, liveInfo: null, zoom: "focus",
              }));
              assertNoBadSvgCoords(tFocus, `${runId}-focus`);
              assertNoScoreChartCollisions(tFocus, `${runId}-focus`);

              const tTask = expand(exp.TaskEvolutionMatrix({
                view, catalog: {}, onPick: () => {}, liveInfo: null,
              }));
              assert(renderText(tTask).includes("平均增益"), `${runId}: missing task matrix`);

              const tEp = expand(exp.EpisodeTrajectoryChart({
                view, catalog: {}, go: () => {}, liveInfo: null, taskFilter: "",
              }));
              assertNoBadSvgCoords(tEp, `${runId}-ep`);

              summary[runId] = {
                frontier: analytics.frontier.length,
                diag: analytics.diagnostics.map((d) => d.kind),
                usableEps: analytics.episodeStats.usableCount,
              };
            }
            // evo:7fa21a9920cd had huge incumbent drift (0.181 -> 0.033 -> 0.175)
            assert(summary["evo:7fa21a9920cd"].diag.includes("incumbent_drift"));
            // evo:f66f49531b52 had single-task/variance drag + incumbent drift
            assert(summary["evo:f66f49531b52"].diag.includes("incumbent_drift"));
            return summary;
            """,
            {"views": views},
        )
        self.assertGreater(out["evo:23336384a1aa"]["usableEps"], 100)

    def test_edge_cases_empty_live_only_and_malformed_candidates(self) -> None:
        out = _run_client_vm(
            r"""
            // 1. Empty run (no rounds, no liveInfo): ScoreCard returns null safely
            const emptyView = {
              run_id: "evo:empty", status: "running",
              seed: { digest: "s0", name: "seed" }, incumbent: "s0",
              config: { generations: 3, candidates: 2 },
              suite: { id: "s", train: ["t1", "t2", "t3"] },
              gates: { test: "t", min_delta: 0.005, confidence: 0.95 },
              rounds: [], adoptions: [],
            };
            resetHooks();
            const emptyRes = expand(exp.ScoreCard({
              view: emptyView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            assert.strictEqual(emptyRes, null);

            // 2. Gen 0 in-progress (liveInfo only, 0 settled rounds)
            const liveView = {
              ...emptyView,
              rounds: [{
                generation: 0, incumbent: "s0", finished: false,
                candidates: [], episodes: [], relay_stages: [],
              }],
            };
            const liveEpEntry = {
              episode: "ep:live1", task: "t1", harness: "s0", role: "incumbent",
              status: "finished", score: 0.12, score_status: "ok",
            };
            const liveInfo = {
              generation: 0, round: liveView.rounds[0],
              entries: [liveEpEntry], scored: [liveEpEntry],
              provisionalIncumbent: 0.12, incTasksDone: 1, totalTasks: 3,
              candidates: new Map(),
            };
            resetHooks();
            const liveTree = expand(exp.ScoreCard({
              view: liveView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo,
            }));
            assert(liveTree !== null);
            assertNoBadSvgCoords(liveTree, "live-gen0");
            const liveEp = expand(exp.EpisodeTrajectoryChart({
              view: liveView, catalog: {}, go: () => {}, liveInfo, taskFilter: "",
            }));
            assertNoBadSvgCoords(liveEp, "live-gen0-ep");
            const emptyFilter = expand(exp.EpisodeTrajectoryChart({
              view: liveView, catalog: {}, go: () => {}, liveInfo, taskFilter: "t3",
            }));
            assert(renderText(emptyFilter).includes("还没有已评分回合"));

            // 3. Candidate with missing_tasks and pruned_after_replicate_0 must NOT be promising
            assert.strictEqual(exp.classifyCandidate({
              side: "noise", provisional: false,
              decision: { delta: 0.05, reason: "missing_tasks:t1", tasks: [{ delta: 0.05 }] },
            }, 0.005), "noise");
            assert.strictEqual(exp.classifyCandidate({
              side: "noise", provisional: false,
              decision: {
                delta: 0.05, reason: "pruned_after_replicate_0", tasks: [{ delta: 0.05 }],
              },
            }, 0.005), "noise");

            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_new_evolution_form_bonferroni_cliff_warning_and_quick_fix(self) -> None:
        out = _run_client_vm(
            r"""
            const catalog = {
              suites: [{
                id: "greenhouse.wide.climate@2", title: "温室宽任务", recommended: true,
                repeats: 2, train: ["t0","t1","t2","t3","t4","t5","t6","t7"], holdout_tasks: 2,
                gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
                signed_rank_critical: { "1": 3, "2": 2, "3": 1, "4": 0, "5": 0, "6": 0 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 6, candidates: 4, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 20, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: false, use_prior_runs: false,
                relay_stages: 1, relay_batch: 0, relay_candidates: 0,
              },
              models: { routes: [] },
            };
            resetHooks();
            let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const text4 = renderText(tree);
            assert(
              text4.includes("c = 0") && text4.includes("8/8 全部更好"),
              `Expected c=0 warning for k=4: ${text4}`,
            );
            const fixBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).includes("终审 1 候选 + 2 阶段接力"),
            )[0];
            assert(fixBtn, "Expected one-click fix button for Bonferroni cliff");
            fixBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const textAfter = renderText(tree);
            assert(
              !textAfter.includes("c = 0"),
              "Warning should disappear after applying 1-candidate + 2-stage relay",
            );
            // Exploratory breadth must be preserved (relay_candidates kept at 4)
            assert(
              textAfter.includes("当前自动为 4 个并行候选"),
              `Expected preserved relay_candidates=4: ${textAfter}`,
            );

            // Check unreachable candidate count (n=5 signed_rank, k=1 ok, k=2 -> c=-1)
            const smallCatalog = {
              ...catalog,
              suites: [{
                ...catalog.suites[0], id: "small.sr@1", train: ["t0","t1","t2","t3","t4"],
                signed_rank_critical: { "1": 0, "2": -1, "3": -1, "4": -1, "5": -1, "6": -1 },
              }],
              evolve_defaults: { ...catalog.evolve_defaults, candidates: 2 },
            };
            resetHooks();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: smallCatalog }));
            const dangerText = renderText(tree);
            assert(dangerText.includes("超过 5 个训练任务的符号秩检验上限"), dangerText);
            const dangerFixBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).includes("终审 1 候选 + 2 阶段接力"),
            )[0];
            assert(dangerFixBtn, "Expected one-click fix button also when srCrit < 0");
            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_new_evolution_form_and_analytics_parity_with_effective_relay_finalists(self) -> None:
        # V31 Pillar 5: Under MIN_STAGE_MINUTES=20.0, evolver_minutes=35 collapses relay_stages=2 to 1 stage,
        # while evolver_minutes=60 activates 2 stages!
        self.assertEqual(
            EvolveConfig(suite="greenhouse.wide.climate@2", relay_stages=2, evolver_minutes=35).stages, 1
        )
        self.assertEqual(
            EvolveConfig(suite="greenhouse.wide.climate@2", relay_stages=2, evolver_minutes=60).stages, 2
        )
        cfg_relay = EvolveConfig(
            suite="greenhouse.wide.climate@2",
            generations=6,
            candidates=4,
            repeats=2,
            minutes=30,
            evolver_minutes=70,
            relay_stages=2,
            concurrency=4,
        )
        first_r, later_r = cfg_relay.episodes_per_round(8, test="signed_rank", confidence=0.95)
        expected_relay_eps = first_r + cfg_relay.generations * later_r
        # N<=8 relay promotes 1 finalist: 8*2 + 6*(8*2*(1+1) + 2*4*4) = 16 + 6*64 = 400 (NOT 688 from raw k=4)
        self.assertEqual(expected_relay_eps, 400)

        cfg_small_t = EvolveConfig(
            suite="small.tfallback@1",
            generations=4,
            candidates=4,
            repeats=2,
            minutes=30,
            evolver_minutes=70,
            relay_stages=2,
            concurrency=4,
        )
        # Under one-sided 95%, N=4 has signed_rank_critical(4, 0.05) == -1 (falls back to tasks_t)
        first_s, later_s = cfg_small_t.episodes_per_round(4, test="signed_rank", confidence=0.95)
        expected_small_eps = first_s + cfg_small_t.generations * later_s

        # Build a new capped relay run (1 finalist settled in Gen 1) vs historical 4-finalist cliff run
        capped_view = _screenshot_like_view()
        capped_view["config"]["relay_stages"] = 2
        capped_view["config"]["evolver_minutes"] = 70
        capped_view["rounds"] = capped_view["rounds"][:2]
        capped_view["rounds"][1]["candidates"] = capped_view["rounds"][1]["candidates"][:1]

        historical_view = _screenshot_like_view()
        historical_view["config"]["relay_stages"] = 2
        historical_view["config"]["evolver_minutes"] = 70
        historical_view["gates"]["confidence"] = 0.975  # historical 2-sided 95% tail (c=0 at k=4)

        paused_view = _paused_relay_view()

        out = _run_client_vm(
            r"""
            const { expectedRelayEps, expectedSmallEps, cappedView, historicalView, pausedView } = payload;
            const baseCatalog = {
              suites: [{
                id: "greenhouse.wide.climate@2", title: "温室宽任务", recommended: true,
                repeats: 2, train: ["t0","t1","t2","t3","t4","t5","t6","t7"], holdout_tasks: 2,
                gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
                signed_rank_critical: { "1": 5, "2": 3, "3": 2, "4": 2, "5": 1, "6": 1 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 6, candidates: 4, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 70, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: false, use_prior_runs: false,
                relay_stages: 2, relay_batch: 0, relay_candidates: 0,
              },
              models: { routes: [] },
            };

            // 0. Under V31 MIN_STAGE_MINUTES=20, relay_stages=2 with evolver_minutes=35 collapses to 1 stage in UI,
            //    while evolver_minutes=60 and 65 stay 2-stage relay (matching backend EvolveConfig.stages).
            resetHooks();
            const starvedCat = {
              ...baseCatalog,
              min_stage_minutes: 20,
              evolve_defaults: { ...baseCatalog.evolve_defaults, evolver_minutes: 35, relay_stages: 2 },
            };
            const starvedText = renderText(expand(exp.NewEvolutionForm({ go: () => {}, catalog: starvedCat })));
            assert(
              starvedText.includes("每阶段的评审至少要 20 分钟") && starvedText.includes("单段全量"),
              `Expected 35m relay_stages=2 collapse notice in UI: ${starvedText}`,
            );
            resetHooks();
            const modeACat = {
              ...baseCatalog,
              min_stage_minutes: 20,
              evolve_defaults: { ...baseCatalog.evolve_defaults, evolver_minutes: 60, relay_stages: 2 },
            };
            const modeAText = renderText(expand(exp.NewEvolutionForm({ go: () => {}, catalog: modeACat })));
            assert(
              !modeAText.includes("每阶段的评审至少要") && modeAText.includes("上限收敛为 1 个"),
              `Expected 60m relay_stages=2 to stay active 2-stage relay in UI: ${modeAText}`,
            );

            // 1. Relay active (rs=2, evolver_minutes=70, k=4 on N=8): capped to finalK=1 (one-sided c=5)
            // Expected hours with finalK=1:
            // (ceil(16/4)*30 + 6*(70 + ceil(32/4)*30))/60 + 6*(2*ceil(16/4)*30)/60 = 57.0h
            resetHooks();
            let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: baseCatalog }));
            const relayText = renderText(tree);
            assert(
              relayText.includes(`最多 ${expectedRelayEps} 个回合`),
              `Expected backend-aligned ${expectedRelayEps} episodes, got: ${relayText}`,
            );
            assert(
              relayText.includes("约 57.0 小时"),
              `Expected finalK=1 hours (57.0), got: ${relayText}`,
            );
            assert(
              relayText.includes("上限收敛为 1 个") && relayText.includes("c = 5"),
              `Expected auto-cap info notice for relay_stages=2: ${relayText}`,
            );
            assert(
              !relayText.includes("c = 0"),
              `Should not emit c=0 warning when relay caps: ${relayText}`,
            );
            const fixBtns = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).includes("终审 1 候选"),
            );
            assert.strictEqual(
              fixBtns.length,
              0,
              "Quick-fix button must not appear when relay auto-cap already avoids c=0",
            );
            // Expanding gate explanation details should describe capped 1-candidate gate (c=5)
            const gateDetails = findAll(
              tree,
              (n) => n.type === "details" && renderText(n).includes("这个任务组怎样决定采纳"),
            )[0];
            assert(gateDetails, "Expected gate explanation details");
            gateDetails.props.onToggle({ currentTarget: { open: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: baseCatalog }));
            const openRelayText = renderText(tree);
            assert(
              openRelayText.includes("1 个候选时") && openRelayText.includes("不超过 5"),
              `Expected designText aligned with finalK=1: ${openRelayText}`,
            );

            // 2. Small signed_rank suite where EVEN k=1 has c < 0 (N=4 at 95% one-sided falls back to tasks_t)
            const fallbackCatalog = {
              ...baseCatalog,
              suites: [{
                ...baseCatalog.suites[0],
                id: "small.tfallback@1",
                train: ["t0","t1","t2","t3"],
                signed_rank_critical: { "1": -1, "2": -1, "3": -1, "4": -1, "5": -1, "6": -1 },
              }],
              evolve_defaults: { ...baseCatalog.evolve_defaults, generations: 4, candidates: 4 },
            };
            for (const relayStages of [1, 2]) {
              const cat = {
                ...fallbackCatalog,
                evolve_defaults: { ...fallbackCatalog.evolve_defaults, relay_stages: relayStages },
              };
              resetHooks();
              tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: cat }));
              const fbText = renderText(tree);
              assert(
                !fbText.includes("超过 4 个训练任务的符号秩检验上限"),
                `Must not emit c<0 danger when k=1 falls back to tasks_t: ${fbText}`,
              );
              assert(
                !fbText.includes("c = 0"),
                `Must not emit c=0 warning on tasks_t fallback: ${fbText}`,
              );
              const fbFixBtns = findAll(
                tree,
                (n) => n.type === "button" && renderText(n).includes("终审 1 候选"),
              );
              assert.strictEqual(
                fbFixBtns.length,
                0,
                "Must not show futile quick-fix when k=1 already has c<0",
              );
              if (relayStages === 2) {
                assert(
                  fbText.includes(`最多 ${expectedSmallEps} 个回合`),
                  `Expected uncapped ${expectedSmallEps} eps on tasks_t fallback: ${fbText}`,
                );
              }
              const fbDetails = findAll(
                tree,
                (n) => n.type === "details" && renderText(n).includes("这个任务组怎样决定采纳"),
              )[0];
              assert(fbDetails, "Expected gate explanation details on fallback suite");
              fbDetails.props.onToggle({ currentTarget: { open: true } });
              rerenderReset();
              tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: cat }));
              assert(
                renderText(tree).includes("自动回退为"),
                `Expected tasks_t fallback explanation in expanded details: ${renderText(tree)}`,
              );
            }

            // 3. Analytics alignment:
            // (a) Capped relay run (1 finalist compared): effectiveK=1, srCritical=5, NO bonferroni_cliff
            const aCap = exp.evolutionAnalytics(cappedView, {}, null);
            assert.strictEqual(aCap.effectiveK, 1);
            assert.strictEqual(aCap.plannedFinalK, 1);
            assert.strictEqual(aCap.srCritical, 5);
            assert(
              !aCap.diagnostics.some((d) => d.kind === "bonferroni_cliff"),
              `Capped 1-finalist relay must not emit bonferroni_cliff: ${JSON.stringify(aCap.diagnostics)}`,
            );
            assert(
              aCap.diagnostics.some((d) => d.kind === "single_task_drag"),
              "Near-miss on c=5 should emit single_task_drag",
            );

            // (b) Paused relay run (0 final-gate compared yet, config.candidates=4, rs=2):
            //     effectiveK uses plannedFinalK=1 (c=5), NOT raw 4
            const aPaused = exp.evolutionAnalytics(pausedView, {}, null);
            assert.strictEqual(aPaused.effectiveK, 1);
            assert.strictEqual(aPaused.plannedFinalK, 1);
            assert.strictEqual(aPaused.srCritical, 5);

            // (c) Historical relay run (bf0c6c988b25, 2-sided 95% eq. tail=0.00625) that evaluated 4 finalists:
            //     still explains historical c=0 cliff while noting current cap=1
            const aHist = exp.evolutionAnalytics(historicalView, {}, null);
            assert.strictEqual(aHist.effectiveK, 4);
            assert.strictEqual(aHist.plannedFinalK, 1);
            assert.strictEqual(aHist.srCritical, 0);
            const cliff = aHist.diagnostics.find((d) => d.kind === "bonferroni_cliff");
            assert(cliff, "Historical 4-finalist run must still explain bonferroni_cliff");
            assert(cliff.detail.includes("已开启 2 阶段接力快筛"), cliff.detail);
            assert(cliff.detail.includes("收敛至 1 个"), cliff.detail);

            // (d) ConfigCard reflects effective_relay_finalists cap (1 on N<=8)
            const cfgCard = expand(exp.ConfigCard({ view: pausedView, catalog: {}, go: () => {} }));
            assert(renderText(cfgCard).includes("终审上限 1（配置 4）候选"), renderText(cfgCard));

            return { ok: true };
            """,
            {
                "expectedRelayEps": expected_relay_eps,
                "expectedSmallEps": expected_small_eps,
                "cappedView": capped_view,
                "historicalView": historical_view,
                "pausedView": paused_view,
            },
        )
        self.assertTrue(out["ok"])

    def test_score_card_kpi2_shows_relay_frontier_and_no_clip_collisions(self) -> None:
        paused_view = _paused_relay_view(negative_only=False)
        neg_view = _paused_relay_view(negative_only=True)
        out = _run_client_vm(
            r"""
            const { pausedView, negView } = payload;

            // 1. Paused relay run with completed relay stages but no final-gate settled yet
            const a = exp.evolutionAnalytics(pausedView, {}, null);
            assert.strictEqual(a.overallBest, null);
            assert(a.overallRelayBest, "Expected overallRelayBest on paused relay run");
            assert.strictEqual(a.overallRelayBest.label, "g1r1d");
            assert(Math.abs(a.overallRelayBest.after - 0.1886) < 0.002);

            resetHooks();
            const card = expand(exp.ScoreCard({
              view: pausedView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            assertNoBadSvgCoords(card, "paused-relay-card");
            const kpis = findAll(card, (n) => n.props?.className === "eg-kpi").map(renderText);
            assert(kpis.length >= 2, `Expected KPI cards, got ${kpis.length}`);
            const kpi2 = kpis[1];
            assert(!kpi2.includes("暂无比较"), `KPI 2 must not say 暂无比较 when relay frontier exists: ${kpi2}`);
            assert(
              kpi2.includes("g1r1d") && kpi2.includes("+0.189") && kpi2.includes("+0.067"),
              `Expected g1r1d relay leader in KPI 2: ${kpi2}`,
            );
            assert(
              kpi2.includes("接力阶段 1 快筛暂领先") && kpi2.includes("4/4 任务更好"),
              `Expected relay subtitle in KPI 2: ${kpi2}`,
            );

            // 2. ScoreChart in both full & focus zoom has zero clip-mark or label collisions
            for (const showRelay of [false, true]) {
              for (const zoom of ["full", "focus"]) {
                const svg = expand(exp.ScoreChart({
                  view: pausedView, catalog: {}, onPick: () => {}, liveInfo: null, zoom, showRelay,
                }));
                assertNoBadSvgCoords(svg, `paused-${showRelay}-${zoom}`);
                assertNoScoreChartCollisions(svg, `paused-${showRelay}-${zoom}`);
              }
            }

            // 3. When all relay candidates trail incumbent (delta <= 0), label says 快筛最高 (not 暂领先)
            resetHooks();
            const negCard = expand(exp.ScoreCard({
              view: negView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            const negKpi2 = findAll(negCard, (n) => n.props?.className === "eg-kpi").map(renderText)[1];
            assert(negKpi2.includes("g1r1a") && negKpi2.includes("快筛最高"), negKpi2);
            assert(!negKpi2.includes("快筛暂领先"), negKpi2);

            return { ok: true };
            """,
            {"pausedView": paused_view, "negView": neg_view},
        )
        self.assertTrue(out["ok"])

    def test_score_chart_clip_markers_never_collide_with_labels_or_sublabels(self) -> None:
        view = _screenshot_like_view()
        # Craft extreme focus-zoom clipping:
        # - g1a high mean with top clip ▲ (dot near top edge -> tests minY=39 vs ▲@38)
        # - g1b negative mean with bottom clip ▼ (tests subY=255 vs ▼@259)
        # - g1c high top clip + low non-clipped bottom near X-axis
        # - g1d clipped at BOTH top ▲ and bottom ▼
        cands = view["rounds"][1]["candidates"]
        cands[0]["decision"]["delta"] = 0.045
        cands[0]["decision"]["interval"] = [-0.010, 0.250]
        cands[1]["decision"]["delta"] = -0.017
        cands[1]["decision"]["interval"] = [-0.220, 0.035]
        cands[2]["decision"]["delta"] = 0.000
        cands[2]["decision"]["interval"] = [-0.065, 0.180]
        cands[3]["decision"]["delta"] = -0.055
        cands[3]["decision"]["interval"] = [-0.260, 0.200]
        out = _run_client_vm(
            r"""
            const { view } = payload;
            const svg = expand(exp.ScoreChart({
              view, catalog: {}, onPick: () => {}, liveInfo: null, zoom: "focus", showRelay: false,
            }));
            assertNoBadSvgCoords(svg, "extreme-clip-focus");
            const clips = findAll(
              svg,
              (n) => n.type === "text" && n.props?.className === "clip-mark",
            );
            const hasTop = clips.some((n) => renderText(n).includes("▲"));
            const hasBot = clips.some((n) => renderText(n).includes("▼"));
            assert(hasTop && hasBot, `Expected both ▲ and ▼ clip markers, got ${clips.length}`);
            assertNoScoreChartCollisions(svg, "extreme-clip-focus");
            return { clipCount: clips.length };
            """,
            {"view": view},
        )
        self.assertGreaterEqual(out["clipCount"], 4)

    def test_service_evolution_enriches_episode_metadata_and_relay_references_without_cache_mutation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:testvis01", "evolve_started", {
                    "label": "vis test",
                    "config": {"generations": 2, "candidates": 1, "repeats": 1, "relay_stages": 2},
                    "suite": {
                        "id": "s", "title": "S", "train": ["task:A", "task:B"], "holdout_tasks": 0,
                    },
                    "gates": {"test": "t", "min_delta": 0.005, "confidence": 0.95},
                    "seed": {"digest": "seed000", "name": "seed"},
                })
                ledger.append("ep:r1ep", "episode_started", {
                    "task_id": "task:A",
                    "harness": {"digest": "cand1"},
                    "context": {
                        "evolution": "evo:testvis01", "generation": 1, "role": "candidate",
                        "candidate": "r1a", "relay_stage": 1,
                    },
                })
                ledger.append(
                    "ep:r1ep", "episode_submitted", {"accepted": True, "local": {"score": 0.245}}
                )
                ledger.append(
                    "ep:r1ep",
                    "episode_scored",
                    {"score": 0.210, "status": "ok", "references": {"expert": 0.140, "naive": 0.0}},
                )
                ledger.append(
                    "ep:r1ep",
                    "episode_finished",
                    {"status": "finished", "seconds": 120, "tokens": 50000},
                )

                ledger.append("ep:fin1", "episode_started", {
                    "task_id": "task:B",
                    "harness": {"digest": "seed000"},
                    "context": {
                        "evolution": "evo:testvis01", "generation": 0, "role": "incumbent",
                    },
                })
                ledger.append(
                    "ep:fin1", "episode_submitted", {"accepted": True, "local": {"score": 0.180}}
                )
                ledger.append(
                    "ep:fin1",
                    "episode_scored",
                    {"score": 0.150, "status": "ok", "references": {"expert": 0.138, "naive": 0.0}},
                )
                ledger.append(
                    "ep:fin1",
                    "episode_finished",
                    {"status": "finished", "seconds": 90, "tokens": 40000},
                )

                ledger.append(
                    "evo:testvis01", "round_started", {"generation": 0, "incumbent": "seed000"}
                )
                ledger.append("evo:testvis01", "episodes_finished", {
                    "generation": 0,
                    "episodes": [{
                        "episode": "ep:fin1", "task": "task:B", "harness": "seed000",
                        "role": "incumbent", "status": "finished", "score": 0.150,
                    }],
                })
                ledger.append("evo:testvis01", "round_finished", {
                    "generation": 0, "incumbent": "seed000", "adopted": None, "outcome": "baseline",
                })

                ledger.append(
                    "evo:testvis01", "round_started", {"generation": 1, "incumbent": "seed000"}
                )
                ledger.append("evo:testvis01", "relay_stage_finished", {
                    "generation": 1, "stage": 1, "total_stages": 2, "tasks": ["task:A"],
                    "episodes": [{
                        "episode": "ep:r1ep", "task": "task:A", "harness": "cand1",
                        "role": "candidate", "candidate": "r1a", "status": "finished",
                        "score": 0.210,
                    }],
                    "ranking": [], "leader": {"advanced": False},
                })

            service = Service(ledger_path)
            try:
                view = service.evolution("evo:testvis01")
                # Both task:B (round.episodes) and task:A (relay_stages) populated task_references!
                self.assertEqual(view["task_references"]["task:A"]["expert"], 0.140)
                self.assertEqual(view["task_references"]["task:B"]["expert"], 0.138)
                # Episode metadata enriched on both regular and relay episodes
                ep0 = view["rounds"][0]["episodes"][0]
                self.assertIn("started_at", ep0)
                self.assertAlmostEqual(ep0["best_local"], 0.180)
                ep_relay = view["rounds"][1]["relay_stages"][0]["episodes"][0]
                self.assertIn("started_at", ep_relay)
                self.assertAlmostEqual(ep_relay["best_local"], 0.245)
                # Internal cache must remain unmutated
                cached_ep0 = service._evo_views["evo:testvis01"]["rounds"][0]["episodes"][0]
                self.assertNotIn("best_local", cached_ep0)
            finally:
                service.close()

    def test_bf0c6c988b25_judge_timeout_template_progression_and_zero_label_collisions(
        self,
    ) -> None:
        view = _screenshot_like_view()
        tasks = view["suite"]["train"]
        view["config"]["relay_stages"] = 2
        view["config"]["evolver_minutes"] = 70
        # Reproduce exact evo:bf0c6c988b25 quirks:
        # 1) Gen 0/1/2 incumbent overall means close (~0.146/0.154/0.151) while T3 swings -0.103!
        for ep in view["rounds"][0]["episodes"]:
            if ep["role"] == "incumbent":
                ep["score"] = 0.146 + (0.015 if ep["replicate"] == 0 else -0.015)
        for ep in view["rounds"][1]["episodes"]:
            if ep["role"] == "incumbent":
                base = 0.147 if ep["task"] == tasks[3] else 0.155
                ep["score"] = base + (0.015 if ep["replicate"] == 0 else -0.015)
            # g1d has 4 confirmed judge-timeout episodes
            if (
                ep["role"] == "candidate"
                and ep["candidate"] == "d"
                and ep["replicate"] == 0
                and ep["task"] in tasks[:4]
            ):
                ep["status"] = "finished"
                ep["score_status"] = "timeout"
                ep["score_rejudged"] = True
                ep["scored_start"] = True
                ep["score"] = -0.1485
        for ep in view["rounds"][2]["episodes"]:
            if ep["role"] == "incumbent":
                base = 0.044 if ep["task"] == tasks[3] else 0.166
                ep["score"] = base + (0.015 if ep["replicate"] == 0 else -0.015)
        # 2) Add dense 2-stage relay in Gen 1 (including carried leader r2_lead)
        view["rounds"][1]["relay_stages"] = [
            {
                "stage": 1, "finished": True, "tasks": tasks[:4],
                "leader": {
                    "advanced": True, "name": "r1c", "label": "g1r1c",
                    "mean_delta": 0.0406, "better": 4, "paired": 4,
                },
                "candidates": [
                    {"name": "r1c", "digest": "cand-1-c-digest"},
                    {"name": "r1a", "digest": "cand-1-d-digest"},
                ],
                "ranking": [
                    {
                        "name": "r1c", "label": "g1r1c", "digest": "cand-1-c-digest",
                        "mean_delta": 0.0406, "mean_score": 0.180, "paired": 4, "better": 4,
                        "task_deltas": [
                            {"task": t, "delta": 0.04, "candidate": 0.18, "incumbent": 0.14}
                            for t in tasks[:4]
                        ],
                    },
                    {
                        "name": "r1a", "label": "g1r1a", "digest": "cand-1-d-digest",
                        "mean_delta": 0.0288, "mean_score": 0.168, "paired": 4, "better": 3,
                        "task_deltas": [
                            {"task": t, "delta": 0.03, "candidate": 0.17, "incumbent": 0.14}
                            for t in tasks[:4]
                        ],
                    },
                ],
                "episodes": [
                    {
                        "episode": f"ep:r1-{cn}-{i}", "task": t, "harness": dg,
                        "role": "candidate", "candidate": cn, "relay_stage": 1,
                        "replicate": 0, "status": "finished", "score": 0.175, "score_status": "ok",
                    }
                    for cn, dg in [("r1c", "cand-1-c-digest"), ("r1a", "cand-1-d-digest")]
                    for i, t in enumerate(tasks[:4])
                ],
            },
            {
                "stage": 2, "finished": True, "tasks": tasks[4:],
                "leader": {
                    "advanced": True, "name": "r2a", "label": "g1r2a",
                    "mean_delta": 0.0115, "better": 3, "paired": 4,
                },
                "candidates": [
                    {
                        "name": "r2a", "digest": "cand-1-a-digest",
                        "base": {"digest": "cand-1-d-digest", "label": "g1r1a"},
                    },
                    {"name": "r2b", "digest": "rel-r2b"},
                    {"name": "r2c", "digest": "cand-1-b-digest"},
                    {"name": "r2d", "digest": "rel-r2d"},
                    {"name": "r2_lead", "digest": "cand-1-c-digest", "carried_leader": True},
                ],
                "ranking": [
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "cand-1-a-digest",
                        "mean_delta": 0.0115, "mean_score": 0.175, "paired": 4, "better": 3,
                        "task_deltas": [
                            {"task": t, "delta": 0.012, "candidate": 0.175, "incumbent": 0.163}
                            for t in tasks[4:]
                        ],
                    },
                    {
                        "name": "r2c", "label": "g1r2c", "digest": "cand-1-b-digest",
                        "mean_delta": 0.005, "mean_score": 0.168, "paired": 4, "better": 2,
                        "task_deltas": [
                            {"task": t, "delta": 0.005, "candidate": 0.168, "incumbent": 0.163}
                            for t in tasks[4:]
                        ],
                    },
                    {
                        "name": "r2b", "label": "g1r2b", "digest": "rel-r2b",
                        "mean_delta": -0.01, "mean_score": 0.153, "paired": 4, "better": 1,
                        "task_deltas": [
                            {"task": t, "delta": -0.01, "candidate": 0.153, "incumbent": 0.163}
                            for t in tasks[4:]
                        ],
                    },
                    {
                        "name": "r2d", "label": "g1r2d", "digest": "rel-r2d",
                        "mean_delta": -0.02, "mean_score": 0.143, "paired": 4, "better": 1,
                        "task_deltas": [
                            {"task": t, "delta": -0.02, "candidate": 0.143, "incumbent": 0.163}
                            for t in tasks[4:]
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g1r1c", "digest": "cand-1-c-digest",
                        "mean_delta": 0.002, "mean_score": 0.165, "paired": 4, "better": 2,
                        "task_deltas": [
                            {"task": t, "delta": 0.002, "candidate": 0.165, "incumbent": 0.163}
                            for t in tasks[4:]
                        ],
                    },
                ],
                "episodes": [
                    {
                        "episode": f"ep:r2-{cn}-{i}", "task": t, "harness": dg,
                        "role": "candidate", "candidate": cn, "relay_stage": 2,
                        "replicate": 0, "status": "finished", "score": 0.165, "score_status": "ok",
                    }
                    for cn, dg in [
                        ("r2a", "cand-1-a-digest"),
                        ("r2b", "rel-r2b"),
                        ("r2c", "cand-1-b-digest"),
                        ("r2d", "rel-r2d"),
                        ("r2_lead", "cand-1-c-digest"),
                    ]
                    for i, t in enumerate(tasks[4:])
                ],
            },
        ]
        # 3) Add template_attribution showing deterministic template jump 0.000 -> +0.167 -> +0.174
        view["rounds"][1]["template_attribution"] = {
            "status": "complete",
            "arms": {
                "incumbent": {
                    "tasks": {t: {"template": {"score": 0.0, "status": "ok"}} for t in tasks}
                },
                "a": {
                    "tasks": {t: {"template": {"score": 0.1670, "status": "ok"}} for t in tasks}
                },
                "d": {
                    "tasks": {
                        t: {"template": {"score": 0.1620, "status": "timeout" if i < 3 else "ok"}}
                        for i, t in enumerate(tasks)
                    }
                },
            },
        }
        view["rounds"][2]["template_attribution"] = {
            "status": "complete",
            "arms": {
                "incumbent": {
                    "tasks": {t: {"template": {"score": 0.0, "status": "ok"}} for t in tasks}
                },
                "a": {
                    "tasks": {t: {"template": {"score": 0.1741, "status": "ok"}} for t in tasks}
                },
            },
        }
        # 4) In-progress Gen 3 round; historical bf0c6c988b25 ran under 2-sided 95% (one-sided 0.975 tail)
        view["gates"]["confidence"] = 0.975
        view["rounds"].append({
            "generation": 3, "incumbent": "seeddigest000000", "finished": False,
            "adopted": None, "candidates": [], "episodes": [], "relay_stages": [],
        })

        out = _run_client_vm(
            r"""
            const { view } = payload;
            const a = exp.evolutionAnalytics(view, {}, null);
            assert.strictEqual(a.episodeStats.judgeTimeoutCount, 4, "Must count 4 judge timeouts");
            assert(
              a.episodeStats.maxSpread < 0.06,
              `Judge timeout must not corrupt maxSpread: ${a.episodeStats.maxSpread}`,
            );
            assert(
              a.bestTemplate && Math.abs(a.bestTemplate.mean - 0.1741) < 1e-4,
              "Must surface best deterministic template",
            );
            const diagKinds = a.diagnostics.map((d) => d.kind);
            assert(diagKinds.includes("bonferroni_cliff"), `Missing bonferroni_cliff: ${diagKinds}`);
            assert(diagKinds.includes("judge_timeout"), `Missing judge_timeout: ${diagKinds}`);
            assert(diagKinds.includes("incumbent_drift"), `Missing incumbent_drift: ${diagKinds}`);
            const cliff = a.diagnostics.find((d) => d.kind === "bonferroni_cliff");
            assert(
              cliff.detail.includes("已开启 2 阶段接力快筛"),
              `Expected relay-aware cliff advice: ${cliff.detail}`,
            );

            // ScoreCard KPIs show seed trajectory, template progression, and judge timeout count
            resetHooks();
            const card = expand(exp.ScoreCard({
              view, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            assertNoBadSvgCoords(card, "bf0c-card");
            const cardText = renderText(card);
            assert(cardText.includes("模板直评"), cardText);
            assert(cardText.includes("+0.174"), cardText);
            assert(cardText.includes("裁判超时 4"), cardText);
            assert(cardText.includes("各代实测"), cardText);

            // Zero label, clip-mark & X-axis collisions in ScoreChart across all modes
            for (const showRelay of [false, true]) {
              for (const zoom of ["full", "focus"]) {
                const svg = expand(exp.ScoreChart({
                  view, catalog: {}, onPick: () => {}, liveInfo: null, zoom, showRelay,
                }));
                assertNoBadSvgCoords(svg, `bf0c-sc-${showRelay}-${zoom}`);
                assertNoScoreChartCollisions(svg, `bf0c-sc-${showRelay}-${zoom}`);
              }
            }

            // TaskEvolutionMatrix includes 模板直评 row and judge-timeout ⏱ badges
            const mat = expand(exp.TaskEvolutionMatrix({
              view, catalog: {}, onPick: () => {}, liveInfo: null,
            }));
            const matText = renderText(mat);
            assert(
              matText.includes("模板直评") && matText.includes("+0.174") && matText.includes("⏱"),
              matText,
            );

            // EpisodeTrajectoryChart: 0 arm-label collisions, distinct judge-timeout & clip mode
            for (const showRelay of [false, true]) {
              for (const excludeJudgeTimeout of [false, true]) {
                const ep = expand(exp.EpisodeTrajectoryChart({
                  view, catalog: {}, go: () => {}, liveInfo: null,
                  taskFilter: "", showRelay, excludeJudgeTimeout,
                }));
                assertNoBadSvgCoords(ep, `bf0c-ep-${showRelay}-${excludeJudgeTimeout}`);
                const epSvg = findAll(ep, (n) => n.type === "svg")[0];
                const armLbls = findAll(
                  epSvg,
                  (n) => n.type === "text" && n.props?.style?.fontSize === "10px",
                ).map((n) => ({
                  text: renderText(n).trim(), x: Number(n.props.x), y: Number(n.props.y),
                }));
                for (let i = 0; i < armLbls.length; i++) {
                  for (let j = i + 1; j < armLbls.length; j++) {
                    const hit = Math.abs(armLbls[i].x - armLbls[j].x) < 34
                      && Math.abs(armLbls[i].y - armLbls[j].y) < 11;
                    assert(
                      !hit,
                      `Episode arm collision (${showRelay}/${excludeJudgeTimeout}): `
                        + `${armLbls[i].text} vs ${armLbls[j].text}`,
                    );
                  }
                }
                const jtoNode = findAll(
                  epSvg,
                  (n) => String(n.props?.className || "").includes("ep-dot"),
                ).find((n) => renderText(n).includes("g1-d-0-0"));
                assert(jtoNode, "Expected judge-timeout episode dot");
                assert(renderText(jtoNode).includes("裁判评分超时"), renderText(jtoNode));
                if (excludeJudgeTimeout) {
                  assert.strictEqual(
                    jtoNode.type,
                    "text",
                    "Expected clipped ▼ text marker when excludeJudgeTimeout=true",
                  );
                } else {
                  assert.strictEqual(
                    jtoNode.props.style.stroke,
                    "var(--dsw-alias-state-error-primary)",
                  );
                  assert(
                    jtoNode.props.style.strokeDasharray,
                    "Expected dashed stroke on judge-timeout episode",
                  );
                }
              }
            }
            return { ok: true, diagKinds };
            """,
            {"view": view},
        )
        self.assertTrue(out["ok"])

    def test_edge_cases_rank_critical_kpi2_relay_live_and_partial_round_cliff(self) -> None:
        paused_view = _paused_relay_view(negative_only=False)
        out = _run_client_vm(
            r"""
            const { pausedView } = payload;
            const tasks = pausedView.suite.train;
            const g0Eps = pausedView.rounds[0].episodes;

            // 1. rankCritical must NOT clamp k > 6 to key "6" (one-sided N=8, conf=0.95 -> k=7 => c=0, k=13,14 => c=-1)
            const suite8 = {
              id: "greenhouse.wide.climate@2", title: "温室", recommended: true, repeats: 2,
              train: tasks, holdout_tasks: 2,
              gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
              signed_rank_critical: { "1": 5, "2": 3, "3": 2, "4": 2, "5": 1, "6": 1 },
            };
            assert.strictEqual(exp.rankCritical(suite8, 7), 0);
            assert.strictEqual(exp.rankCritical(suite8, 13), -1);
            assert.strictEqual(exp.rankCritical(suite8, 14), -1);
            const baseDefaults = {
              harness: "seed", generations: 4, candidates: 13, repeats: 2, minutes: 30,
              tokens: 5000000, model: "", evolver_minutes: 60, evolver_tokens: 6000000,
              evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
              auto_resume: true, check_adoptions: false, method_research: "autonomous",
              local_selection: "walk_forward/1", template_fast_track: false,
              auto_fast_track: true, early_prune: false, use_prior_runs: false,
              relay_stages: 2, relay_batch: 0, relay_candidates: 0,
            };
            for (const rs of [1, 2]) {
              const cat = {
                suites: [suite8],
                evolve_defaults: { ...baseDefaults, relay_stages: rs },
                models: { routes: [] },
              };
              resetHooks();
              let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: cat }));
              const txt = renderText(tree);
              assert(
                txt.includes("超过 8 个训练任务的符号秩检验上限"),
                `Expected unreachable danger for k=8 rs=${rs}: ${txt}`,
              );
              const det = findAll(
                tree,
                (n) => n.type === "details" && renderText(n).includes("这个任务组怎样决定采纳"),
              )[0];
              det.props.onToggle({ currentTarget: { open: true } });
              rerenderReset();
              tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog: cat }));
              assert(
                renderText(tree).includes("符号秩检验通不过"),
                `Expected designText aligned with danger for k=8 rs=${rs}`,
              );
            }

            // 2. Non-integer candidates ("2.5") truncated cleanly to integer 2
            const floatCat = {
              suites: [suite8],
              evolve_defaults: { ...baseDefaults, candidates: "2.5", relay_stages: 2 },
              models: { routes: [] },
            };
            resetHooks();
            const floatTxt = renderText(
              expand(exp.NewEvolutionForm({ go: () => {}, catalog: floatCat })),
            );
            assert(!floatTxt.includes("2.5"), `Must truncate non-integer candidates: ${floatTxt}`);

            // 3. ScoreCard KPI 2 on finished relay_no_viable_candidate round says 未进全量终审
            const finishedNoViable = {
              ...pausedView,
              status: "finished",
              rounds: [
                pausedView.rounds[0],
                {
                  generation: 1, incumbent: pausedView.incumbent, finished: true,
                  outcome: "relay_no_viable_candidate", candidates: [], episodes: [],
                  relay_stages: [{
                    stage: 1, total_stages: 2, finished: true, tasks: tasks.slice(0, 4),
                    candidates: [{ name: "r1a", digest: "d1a" }],
                    ranking: [{
                      name: "r1a", label: "g1r1a", digest: "d1a", paired: 4, better: 1,
                      mean_delta: -0.015, mean_score: 0.107,
                      task_deltas: tasks.slice(0, 4).map((t, i) => ({
                        task: t, delta: i === 0 ? 0.005 : -0.02, candidate: 0.107, incumbent: 0.122,
                      })),
                    }],
                    leader: { advanced: false, name: "r1a" }, episodes: [],
                  }],
                },
              ],
            };
            resetHooks();
            const nvCard = expand(exp.ScoreCard({
              view: finishedNoViable, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            const nvKpi2 = findAll(nvCard, (n) => n.props?.className === "eg-kpi")
              .map(renderText)[1];
            assert(nvKpi2.includes("未进全量终审") && !nvKpi2.includes("待全量终审"), nvKpi2);

            // 4. ScoreCard KPI 2 on carried leader spanning Stage 1 & 2 (8/8) shows 接力阶段 1–2
            const carriedView = {
              ...pausedView,
              rounds: [
                pausedView.rounds[0],
                {
                  generation: 1, incumbent: pausedView.incumbent, finished: false,
                  candidates: [], episodes: [],
                  relay_stages: [
                    {
                      stage: 1, total_stages: 2, finished: true, tasks: tasks.slice(0, 4),
                      candidates: [{ name: "r1b", digest: "d1b" }],
                      ranking: [{
                        name: "r1b", label: "g1r1b", digest: "d1b", paired: 4, better: 4,
                        mean_delta: 0.075, mean_score: 0.197,
                        task_deltas: tasks.slice(0, 4).map((t) => ({
                          task: t, delta: 0.075, candidate: 0.197, incumbent: 0.122,
                        })),
                      }],
                      leader: { advanced: true, name: "r1b" }, episodes: [],
                    },
                    {
                      stage: 2, total_stages: 2, finished: true, tasks: tasks.slice(4),
                      candidates: [{ name: "r2_lead", digest: "d1b", carried_leader: true }],
                      ranking: [{
                        name: "r2_lead", label: "g1r1b", digest: "d1b", paired: 4, better: 4,
                        mean_delta: 0.065, mean_score: 0.187,
                        task_deltas: tasks.slice(4).map((t) => ({
                          task: t, delta: 0.065, candidate: 0.187, incumbent: 0.122,
                        })),
                      }],
                      leader: { advanced: true, name: "r2_lead" }, episodes: [],
                    },
                  ],
                },
              ],
            };
            resetHooks();
            const carCard = expand(exp.ScoreCard({
              view: carriedView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo: null,
            }));
            const carKpi2 = findAll(carCard, (n) => n.props?.className === "eg-kpi")
              .map(renderText)[1];
            assert(carKpi2.includes("接力阶段 1–2") && carKpi2.includes("8/8 任务更好"), carKpi2);

            // 5. In-progress final-gate liveInfo overrides earlier relay stage in KPI 2
            const liveFinalView = {
              ...pausedView,
              status: "running",
              rounds: [
                pausedView.rounds[0],
                {
                  ...pausedView.rounds[1],
                  plan: { id: "p1", candidates: [{ name: "a", digest: "rel-51-2d" }] },
                },
              ],
            };
            const liveInfo = {
              generation: 1, round: liveFinalView.rounds[1], entries: [], scored: [],
              provisionalIncumbent: 0.122, incTasksDone: 5, totalTasks: 8,
              candidates: new Map([["a", {
                candidate: { name: "a", digest: "rel-51-2d", status: "proposed" },
                delta: 0.055, after: 0.177, before: 0.122, interval: [0.02, 0.09], side: "above",
                paired: 5, totalTasks: 8, better: 5, candScored: 10, taskPoints: [],
              }]]),
            };
            resetHooks();
            const liveCard = expand(exp.ScoreCard({
              view: liveFinalView, catalog: {}, onPick: () => {}, go: () => {}, liveInfo,
            }));
            const liveKpi2 = findAll(liveCard, (n) => n.props?.className === "eg-kpi")
              .map(renderText)[1];
            assert(
              liveKpi2.includes("g1a") && liveKpi2.includes("全量终审暂估领先")
                && liveKpi2.includes("5/5 任务更好") && liveKpi2.includes("进行中 5/8"),
              liveKpi2,
            );

            // 6. Round with 4 planned candidates where 2 failed still detects bonferroni_cliff (tail=0.00625 -> c=0)
            const partial4View = {
              run_id: "evo:partial4", status: "finished",
              seed: { digest: "s0", name: "seed" }, incumbent: "s0",
              config: { generations: 1, candidates: 4, repeats: 2, relay_stages: 1 },
              suite: { id: "s", train: tasks },
              gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.975 },
              rounds: [
                {
                  generation: 0, incumbent: "s0", finished: true,
                  candidates: [], episodes: g0Eps, relay_stages: [],
                },
                {
                  generation: 1, incumbent: "s0", finished: true, episodes: g0Eps, relay_stages: [],
                  candidates: [
                    {
                      name: "a", digest: "da", status: "not_adopted",
                      decision: {
                        adopted: false, basis: "tasks_signed_rank", confidence: 0.9875,
                        delta: 0.025, interval: [-0.01, 0.05], reason: "interval_crosses_zero",
                        tasks: tasks.map((t, i) => ({
                          task: t, candidate: 0.145, incumbent: 0.12,
                          delta: i === 7 ? -0.01 : 0.03,
                        })),
                      },
                    },
                    {
                      name: "b", digest: "db", status: "not_adopted",
                      decision: {
                        adopted: false, basis: "tasks_signed_rank", confidence: 0.9875,
                        delta: -0.01, interval: [-0.05, 0.02], reason: "below_practical_delta",
                        tasks: tasks.map((t) => ({
                          task: t, candidate: 0.11, incumbent: 0.12, delta: -0.01,
                        })),
                      },
                    },
                    { name: "c", digest: "dc", status: "failed", decision: null },
                    { name: "d", digest: "dd", status: "failed", decision: null },
                  ],
                },
              ],
            };
            const aPart = exp.evolutionAnalytics(partial4View, {}, null);
            assert.strictEqual(aPart.effectiveK, 4);
            assert.strictEqual(aPart.srCritical, 0);
            assert(
              aPart.diagnostics.some((d) => d.kind === "bonferroni_cliff"),
              `Expected bonferroni_cliff on partial 4-cand round: ${JSON.stringify(aPart.diagnostics)}`,
            );

            // 7. Zero label-to-dot overlaps on dense multi-stage paused relay chart
            const densePaused = {
              ...pausedView,
              rounds: [
                pausedView.rounds[0],
                {
                  ...pausedView.rounds[1],
                  relay_stages: [
                    {
                      ...pausedView.rounds[1].relay_stages[0],
                      candidates: [
                        ...pausedView.rounds[1].relay_stages[0].candidates,
                        { name: "r1a", digest: "rel-51-1a" },
                      ],
                      ranking: [
                        ...pausedView.rounds[1].relay_stages[0].ranking,
                        {
                          name: "r1a", label: "g1r1a", digest: "rel-51-1a",
                          paired: 4, better: 3, mean_delta: 0.027, mean_score: 0.115,
                          task_deltas: tasks.slice(0, 4).map((t, i) => ({
                            task: t, delta: [0.05, 0.04, 0.03, -0.012][i],
                            candidate: 0.115, incumbent: 0.088,
                          })),
                        },
                      ],
                    },
                    {
                      ...pausedView.rounds[1].relay_stages[1],
                      candidates: [
                        ...pausedView.rounds[1].relay_stages[1].candidates,
                        { name: "r2a", digest: "rel-51-2a" },
                        { name: "r2c", digest: "rel-51-2c" },
                        { name: "r2b", digest: "rel-51-2b" },
                      ],
                      ranking: [
                        ...pausedView.rounds[1].relay_stages[1].ranking,
                        {
                          name: "r2a", label: "g1r2a", digest: "rel-51-2a",
                          paired: 4, better: 4, mean_delta: 0.047, mean_score: 0.202,
                          task_deltas: tasks.slice(4).map((t, i) => ({
                            task: t, delta: [0.09, 0.06, 0.03, 0.008][i],
                            candidate: 0.202, incumbent: 0.155,
                          })),
                        },
                        {
                          name: "r2c", label: "g1r2c", digest: "rel-51-2c",
                          paired: 4, better: 4, mean_delta: 0.039, mean_score: 0.194,
                          task_deltas: tasks.slice(4).map((t, i) => ({
                            task: t, delta: [0.055, 0.045, 0.035, 0.021][i],
                            candidate: 0.194, incumbent: 0.155,
                          })),
                        },
                        {
                          name: "r2b", label: "g1r2b", digest: "rel-51-2b",
                          paired: 4, better: 4, mean_delta: 0.037, mean_score: 0.192,
                          task_deltas: tasks.slice(4).map((t, i) => ({
                            task: t, delta: [0.052, 0.044, 0.034, 0.018][i],
                            candidate: 0.192, incumbent: 0.155,
                          })),
                        },
                      ],
                    },
                  ],
                },
              ],
            };
            const textW = (text, size = 11) => [...String(text || "")].reduce(
              (w, ch) => w + (/[\u2e80-\uffff]/.test(ch) ? size : size * 0.6), 0,
            );
            for (const zoom of ["full", "focus"]) {
              const svg = expand(exp.ScoreChart({
                view: densePaused, catalog: {}, onPick: () => {}, liveInfo: null, zoom, showRelay: true,
              }));
              assertNoBadSvgCoords(svg, `dense-paused-${zoom}`);
              assertNoScoreChartCollisions(svg, `dense-paused-${zoom}`);
              const dots = [];
              const lbls = [];
              for (const g of findAll(svg, (n) => n.type === "g" && n.props?.className === "cand")) {
                const c = findAll(g, (n) => n.type === "circle")[0];
                const r = findAll(g, (n) => n.type === "rect")[0];
                if (c) dots.push({ x: +c.props.cx, y: +c.props.cy, r: +c.props.r });
                else if (r) {
                  dots.push({
                    x: +r.props.x + (+r.props.width) / 2,
                    y: +r.props.y + (+r.props.height) / 2,
                    r: (+r.props.width) / 2,
                  });
                }
                for (const t of findAll(g, (n) => n.type === "text" && n.props?.className !== "clip-mark")) {
                  lbls.push({
                    text: renderText(t).trim(),
                    cls: t.props?.className || "main",
                    x: +t.props.x,
                    y: +t.props.y,
                  });
                }
              }
              for (const l of lbls) {
                const hw = textW(l.text, l.cls === "delta" ? 10 : 11) / 2;
                const top = l.y - (l.cls === "delta" ? 8 : 9);
                const bot = l.y + 2;
                for (const d of dots) {
                  const hit = Math.abs(l.x - d.x) < hw + d.r && bot > d.y - d.r && top < d.y + d.r;
                  assert(
                    !hit,
                    `dense-paused-${zoom}: label ${l.text}@(${l.x},${l.y}) overlaps dot@(${d.x},${d.y})`,
                  );
                }
              }
            }

            return { ok: true };
            """,
            {"pausedView": paused_view},
        )
        self.assertTrue(out["ok"])

    def test_live_card_phase_filtering_and_reused_incumbent_progress(self) -> None:
        out = _run_client_vm(
            r"""
            const tasks = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"];
            const baseCatalog = { tasks: tasks.map((id) => ({ id, title: id })) };
            const nowIso = new Date().toISOString();
            const earlierIso = new Date(Date.now() - 120000).toISOString();

            // 1) Colab 2 Gen 2 Stage 2 regression:
            //    Stage 1 has 16 finished candidate + 4 finished incumbent episodes (p-s1, relay_stage=1),
            //    Stage 2 has 4 tasks x 3 candidates = 12 slots (p-s2, relay_stage=2): 1 finished + 11 running.
            const stage1Eps = [];
            for (const task_id of tasks.slice(0, 4)) {
              stage1Eps.push({
                episode: `ep:s1-inc-${task_id}`, task_id, status: "finished", score: 0.15,
                score_status: "ok", started_at: earlierIso,
                context: { role: "incumbent", candidate: null, replicate: 0, round_plan: "p-s1", relay_stage: 1 },
              });
            }
            for (const cand of ["r1a", "r1b", "r1c", "r1d"]) {
              for (const task_id of tasks.slice(0, 4)) {
                stage1Eps.push({
                  episode: `ep:s1-${cand}-${task_id}`, task_id, status: "finished", score: 0.18,
                  score_status: "ok", started_at: earlierIso,
                  context: { role: "candidate", candidate: cand, replicate: 0, round_plan: "p-s1", relay_stage: 1 },
                });
              }
            }
            const stage2Eps = [];
            let s2Idx = 0;
            for (const cand of ["r2a", "r2b", "r2_lead"]) {
              for (const task_id of tasks.slice(4, 8)) {
                const finished = s2Idx === 0;
                stage2Eps.push({
                  episode: `ep:s2-${cand}-${task_id}`, task_id,
                  status: finished ? "finished" : "running",
                  score: finished ? 0.21 : null, score_status: finished ? "ok" : null,
                  started_at: nowIso,
                  context: { role: "candidate", candidate: cand, replicate: 0, round_plan: "p-s2", relay_stage: 2 },
                });
                s2Idx += 1;
              }
            }
            const stage2Round = {
              generation: 2, incumbent: "d_inc", started_at: earlierIso, finished: false,
              candidates: [], episodes: [],
              relay_stages: [
                { stage: 1, plan_id: "p-s1", finished: true, tasks: tasks.slice(0, 4),
                  candidates: [{ name: "r1a" }, { name: "r1b" }, { name: "r1c" }, { name: "r1d" }] },
                { stage: 2, plan_id: "p-s2", finished: false, tasks: tasks.slice(4, 8),
                  candidates: [{ name: "r2a" }, { name: "r2b" }, { name: "r2_lead" }] },
              ],
            };
            const stage2View = {
              run_id: "evo:colab2", active: true, incumbent: "d_inc",
              suite: { train: tasks },
              config: { relay_stages: 2, evolver_minutes: 70, repeats: 2, concurrency: 12 },
              rounds: [stage2Round],
            };
            const rawStage2 = [...stage1Eps, ...stage2Eps];
            assert.strictEqual(exp.filterRoundEpisodes(stage2Round, rawStage2).length, 12);
            // Pass UNFILTERED rawStage2 directly to LiveCard to verify LiveCard filters to active stage itself!
            const cardS2 = expand(exp.LiveCard({
              view: stage2View, catalog: baseCatalog, go: () => {}, liveEpisodes: rawStage2, liveInfo: null,
            }));
            const textS2 = renderText(cardS2);
            assert(textS2.includes("接力阶段 2/2 1 / 12 个回合已结束，11 个正在运行"), textS2);
            assert(!textS2.includes("12 / 12"), textS2);
            const barS2 = findAll(cardS2, (n) => n.type === "i" && n.props?.style?.width)[0];
            assert(barS2 && parseFloat(barS2.props.style.width) < 10, `bar width was ${barS2?.props?.style?.width}`);

            // 2) Between Stage 1 finish and Stage 2 plan (relay review): Stage 1 finished episodes MUST NOT leak!
            const reviewRound = {
              generation: 2, incumbent: "d_inc", started_at: earlierIso, finished: false,
              candidates: [], episodes: [],
              relay_stages: [
                { stage: 1, plan_id: "p-s1", finished: true, tasks: tasks.slice(0, 4), candidates: [{ name: "r1a" }] },
              ],
            };
            assert.strictEqual(exp.filterRoundEpisodes(reviewRound, stage1Eps).length, 0);
            const cardRev = expand(exp.LiveCard({
              view: { ...stage2View, rounds: [reviewRound] },
              catalog: baseCatalog, go: () => {}, liveEpisodes: stage1Eps, liveInfo: null,
            }));
            assert.strictEqual(findAll(cardRev, (n) => n.props?.className === "eg-progress").length, 0);

            // 3) Final Gate after Relay Stage 1 + Stage 2:
            //    16 Stage 1 + 12 Stage 2 finished episodes MUST NOT leak into Final Gate done count!
            const finalEps = [
              {
                episode: "ep:f-1", task_id: "t0", status: "finished", score: 0.22, score_status: "ok",
                started_at: nowIso,
                context: { role: "candidate", candidate: "a", replicate: 0, round_plan: "p-final" },
              },
              {
                episode: "ep:f-2", task_id: "t1", status: "finished", score: 0.23, score_status: "ok",
                started_at: nowIso,
                context: { role: "incumbent", candidate: null, replicate: 0, round_plan: "p-final" },
              },
              { episode: "ep:f-3", task_id: "t2", status: "running", started_at: nowIso,
                context: { role: "candidate", candidate: "a", replicate: 0, round_plan: "p-final" } },
              { episode: "ep:f-4", task_id: "t3", status: "running", started_at: nowIso,
                context: { role: "candidate", candidate: "b", replicate: 0, round_plan: "p-final" } },
            ];
            const finalRound = {
              generation: 2, incumbent: "d_inc", started_at: earlierIso, finished: false,
              evolver: { status: "finished" },
              plan: { id: "p-final", candidates: [{ name: "a", digest: "da" }, { name: "b", digest: "db" }] },
              candidates: [
                { name: "a", status: "proposed", digest: "da" },
                { name: "b", status: "proposed", digest: "db" },
              ],
              episodes: [],
              relay_stages: [
                { stage: 1, plan_id: "p-s1", finished: true, tasks: tasks.slice(0, 4), candidates: [{ name: "r1a" }] },
                { stage: 2, plan_id: "p-s2", finished: true, tasks: tasks.slice(4, 8), candidates: [{ name: "r2a" }] },
              ],
            };
            const rawFinal = [...stage1Eps, ...stage2Eps.map((e) => ({ ...e, status: "finished" })), ...finalEps];
            const cardFinal = expand(exp.LiveCard({
              view: { ...stage2View, config: { ...stage2View.config, repeats: 1 }, rounds: [finalRound] },
              catalog: baseCatalog, go: () => {}, liveEpisodes: rawFinal, liveInfo: null,
            }));
            const textFinal = renderText(cardFinal);
            // 8 tasks * 1 repeat * (1 inc + 2 cands) = 24; only 2 Final Gate eps finished, 2 running
            assert(textFinal.includes("这一代 2 / 24 个回合已结束，2 个正在运行"), textFinal);

            // 4) Reused incumbent (round.plan.incumbent_reused = true):
            //    8 tasks * 2 repeats * 2 candidates = 32 scheduled (NOT 48), reaches 32 / 32 (100%)!
            const reusedPlanRound = {
              generation: 2, incumbent: "d_g1a", started_at: earlierIso, finished: false,
              evolver: { status: "finished" },
              plan: {
                id: "p-reuse", incumbent_reused: true,
                candidates: [{ name: "a", digest: "da" }, { name: "b", digest: "db" }],
              },
              candidates: [
                { name: "a", status: "proposed", digest: "da" },
                { name: "b", status: "proposed", digest: "db" },
              ],
              episodes: [], relay_stages: [],
            };
            const candOnly32 = [];
            for (const cand of ["a", "b"]) {
              for (const task_id of tasks) {
                for (const rep of [0, 1]) {
                  candOnly32.push({
                    episode: `ep:r-${cand}-${task_id}-${rep}`, task_id, harness: cand === "a" ? "da" : "db",
                    status: "finished", score: 0.24, score_status: "ok", started_at: nowIso,
                    context: { role: "candidate", candidate: cand, replicate: rep, round_plan: "p-reuse" },
                  });
                }
              }
            }
            const reuseView = {
              run_id: "evo:reuse", active: true, incumbent: "d_g1a",
              suite: { train: tasks },
              config: { relay_stages: 1, evolver_minutes: 60, repeats: 2, concurrency: 8, reuse_incumbent: true },
              rounds: [
                {
                  generation: 1, incumbent: "seed", incumbent_after: "d_g1a", finished: true, adopted: "a",
                  episodes: tasks.map((task, idx) => ({
                    episode: `ep:g1-${idx}`, task, harness: "d_g1a", role: "candidate", candidate: "a",
                    replicate: 0, status: "finished", score: 0.20, score_status: "ok",
                  })),
                },
                reusedPlanRound,
              ],
            };
            const cardReuseDone = expand(exp.LiveCard({
              view: reuseView, catalog: baseCatalog, go: () => {}, liveEpisodes: candOnly32, liveInfo: null,
            }));
            const textReuseDone = renderText(cardReuseDone);
            assert(textReuseDone.includes("这一代 32 / 32 个回合已结束，已复用在任"), textReuseDone);
            const barReuseDone = findAll(cardReuseDone, (n) => n.type === "i" && n.props?.style?.width)[0];
            assert.strictEqual(barReuseDone.props.style.width, "100%");

            // Mid-round reused incumbent (10 done, 4 running -> 10 / 32)
            const candMid = candOnly32.slice(0, 14).map((ep, idx) => (
              idx < 10 ? ep : { ...ep, status: "running", score: null }
            ));
            const cardReuseMid = expand(exp.LiveCard({
              view: reuseView, catalog: baseCatalog, go: () => {}, liveEpisodes: candMid, liveInfo: null,
            }));
            const textReuseMid = renderText(cardReuseMid);
            assert(textReuseMid.includes("这一代 10 / 32 个回合已结束，4 个正在运行，已复用在任"), textReuseMid);

            // Live incumbent fallback safety: if incumbent episodes actually started despite plan flag, total = 48
            const cardFallback = expand(exp.LiveCard({
              view: reuseView, catalog: baseCatalog, go: () => {},
              liveEpisodes: [
                ...candMid,
                { episode: "ep:inc-live", task_id: "t0", status: "running", started_at: nowIso,
                  context: { role: "incumbent", candidate: null, replicate: 0, round_plan: "p-reuse" } },
              ],
              liveInfo: null,
            }));
            const fallbackText = renderText(cardFallback);
            assert(fallbackText.includes("这一代 10 / 48 个回合已结束，5 个正在运行"), fallbackText);

            // 5) liveRoundSummary uses Gen 1 adopted candidate scores (role="candidate") as prior incumbent!
            const liveInfo = exp.liveRoundSummary(reuseView, reusedPlanRound, candOnly32.slice(0, 8));
            const candA = liveInfo.candidates.get("a");
            assert(candA && Math.abs(candA.delta - 0.04) < 1e-6, `expected +0.04 delta, got ${JSON.stringify(candA)}`);

            // 6) Fallback filtering when round_plan is omitted (only relay_stage is set)
            const noPlanEps = [
              { episode: "ep:np1", task_id: "t0", status: "finished",
                context: { role: "candidate", candidate: "r1a", replicate: 0, relay_stage: 1 } },
              { episode: "ep:np2", task_id: "t4", status: "running",
                context: { role: "candidate", candidate: "r2a", replicate: 0, relay_stage: 2 } },
              { episode: "ep:npf", task_id: "t0", status: "running",
                context: { role: "candidate", candidate: "a", replicate: 0 } },
            ];
            assert.deepStrictEqual(
              exp.filterRoundEpisodes(stage2Round, noPlanEps).map((e) => e.episode),
              ["ep:np2"],
            );
            assert.deepStrictEqual(
              exp.filterRoundEpisodes(finalRound, noPlanEps).map((e) => e.episode),
              ["ep:npf"],
            );

            // 7) LiveCard between finished round and next round_started: NO bogus 0 / 32 bar!
            const finishedRound = { ...reusedPlanRound, finished: true };
            const betweenCard = expand(exp.LiveCard({
              view: { ...reuseView, rounds: [finishedRound] },
              catalog: baseCatalog, go: () => {}, liveEpisodes: [], liveInfo: null,
            }));
            const betweenText = renderText(betweenCard);
            assert.strictEqual(findAll(betweenCard, (n) => n.props?.className === "eg-progress").length, 0);
            assert(betweenText.includes("本代已完成，正在整理诊断并准备下一代"), betweenText);

            // 8) LiveCard with planned relay incumbent_tasks shows full denominator immediately!
            const stage1WithInc = {
              generation: 1, incumbent: "seed", started_at: earlierIso, finished: false,
              candidates: [], episodes: [],
              relay_stages: [{
                stage: 1, plan_id: "p-s1-inc", finished: false,
                tasks: tasks.slice(0, 4),
                incumbent_tasks: tasks.slice(0, 4),
                candidates: [{ name: "r1a" }, { name: "r1b" }, { name: "r1c" }],
              }],
            };
            const cardPlannedInc = expand(exp.LiveCard({
              view: { ...stage2View, rounds: [stage1WithInc] },
              catalog: baseCatalog, go: () => {},
              liveEpisodes: [{
                episode: "ep:s1-cand-0", task_id: "t0", status: "running", started_at: nowIso,
                context: { role: "candidate", candidate: "r1a", replicate: 0, round_plan: "p-s1-inc", relay_stage: 1 },
              }],
              liveInfo: null,
            }));
            const textPlannedInc = renderText(cardPlannedInc);
            // 4 tasks * 3 candidates + 4 planned incumbent_tasks = 16 from second 0!
            assert(textPlannedInc.includes("接力阶段 1/2 0 / 16 个回合已结束，1 个正在运行"), textPlannedInc);

            // 9) LiveCard on same-measurement resume:
            //    (a) round.incumbent_reused=false overrides stale plan.incumbent_reused=true immediately (total=48)!
            const resumedDropRound = {
              ...reusedPlanRound,
              resumed_at: nowIso,
              incumbent_reused: false,
            };
            const cardResDrop = expand(exp.LiveCard({
              view: { ...reuseView, rounds: [reuseView.rounds[0], resumedDropRound] },
              catalog: baseCatalog, go: () => {}, liveEpisodes: candMid, liveInfo: null,
            }));
            const textResDrop = renderText(cardResDrop);
            assert(textResDrop.includes("这一代 10 / 48 个回合已结束"), textResDrop);
            assert(!textResDrop.includes("已复用在任"), textResDrop);

            //    (b) round.incumbent_reused=true overrides missing plan flag AND ignores pre-resume incumbent episodes!
            const resumedEnableRound = {
              ...reusedPlanRound,
              plan: { id: "p-reuse", candidates: reusedPlanRound.plan.candidates },
              resumed_at: nowIso,
              incumbent_reused: true,
            };
            const staleIncEp = {
              episode: "ep:stale-inc-t0", task_id: "t0", harness: "d_g1a", status: "finished",
              score: 0.20, score_status: "ok", started_at: earlierIso,
              context: { role: "incumbent", candidate: null, replicate: 0, round_plan: "p-reuse" },
            };
            const cardResEnable = expand(exp.LiveCard({
              view: { ...reuseView, rounds: [reuseView.rounds[0], resumedEnableRound] },
              catalog: baseCatalog, go: () => {}, liveEpisodes: [staleIncEp, ...candMid], liveInfo: null,
            }));
            const textResEnable = renderText(cardResEnable);
            // Stale pre-resume incumbent episode must NOT flip total to 48 nor inflate done from 10 to 11!
            assert(textResEnable.includes("这一代 10 / 32 个回合已结束，4 个正在运行，已复用在任"), textResEnable);

            // 10) toRoundEntry preserves relay_stage so EpisodeTrajectoryChart does not misclassify live Stage 2!
            const s2WithS1Eps = {
              ...stage2Round,
              relay_stages: [
                {
                  ...stage2Round.relay_stages[0],
                  episodes: [{
                    episode: "ep:s1-r1a-t0", task: "t0", role: "candidate", candidate: "r1a",
                    replicate: 0, status: "finished", score: 0.18, score_status: "ok",
                  }],
                },
                stage2Round.relay_stages[1],
              ],
            };
            const s2LiveInfo = exp.liveRoundSummary(stage2View, s2WithS1Eps, [stage2Eps[0]]);
            assert.strictEqual(s2LiveInfo.entries[0].relay_stage, 2);
            const trajS2 = expand(exp.EpisodeTrajectoryChart({
              view: { ...stage2View, rounds: [s2WithS1Eps] },
              catalog: baseCatalog, go: () => {}, liveInfo: s2LiveInfo,
            }));
            const trajS2Text = renderText(trajS2);
            assert(trajS2Text.includes("接力阶段 2 · r2a"), trajS2Text);
            assert(trajS2Text.includes("接力阶段 1 · r1a"), trajS2Text);

            // 11) runFacts, Scoreboard, and EpisodeGrid handle early_prune ("pruned") and reused incumbent cleanly!
            const prunedAndReusedView = {
              run_id: "evo:pr", status: "finished", incumbent: "d_g1a",
              seed: { digest: "seed", name: "seed" },
              suite: { train: ["t0", "t1"] },
              config: { generations: 2, repeats: 2 },
              adoptions: [{ generation: 1, name: "a", digest: "d_g1a", delta: 0.05 }],
              rounds: [
                {
                  generation: 0, incumbent: "seed", incumbent_after: "seed", finished: true,
                  episodes: [
                    {
                      episode: "ep:g0-t0", task: "t0", harness: "seed", role: "incumbent",
                      replicate: 0, status: "finished", score: 0.10, score_status: "ok",
                    },
                    {
                      episode: "ep:g0-t1", task: "t1", harness: "seed", role: "incumbent",
                      replicate: 0, status: "finished", score: 0.10, score_status: "ok",
                    },
                  ],
                  relay_stages: [],
                },
                {
                  generation: 1, incumbent: "seed", incumbent_after: "d_g1a", finished: true,
                  candidates: [
                    { name: "a", status: "adopted", digest: "d_g1a" },
                    { name: "b", status: "not_adopted", digest: "d_g1b" },
                  ],
                  episodes: [
                    {
                      episode: "ep:g0-t0", task: "t0", harness: "seed", role: "incumbent", replicate: 0,
                      status: "finished", score: 0.10, score_status: "ok", reused: true, reused_from_generation: 0,
                    },
                    {
                      episode: "ep:g0-t1", task: "t1", harness: "seed", role: "incumbent", replicate: 0,
                      status: "finished", score: 0.10, score_status: "ok", reused: true, reused_from_generation: 0,
                    },
                    {
                      episode: "ep:g1-a-t0", task: "t0", harness: "d_g1a", role: "candidate", candidate: "a",
                      replicate: 0, status: "finished", score: 0.20, score_status: "ok",
                    },
                    {
                      episode: "ep:g1-a-t1", task: "t1", harness: "d_g1a", role: "candidate", candidate: "a",
                      replicate: 0, status: "finished", score: 0.20, score_status: "ok",
                    },
                    {
                      episode: "ep:g1-b-t0", task: "t0", harness: "d_g1b", role: "candidate", candidate: "b",
                      replicate: 0, status: "finished", score: 0.05, score_status: "ok",
                    },
                    {
                      episode: null, task: "t0", harness: "d_g1b", role: "candidate", candidate: "b",
                      replicate: 1, status: "pruned", tokens: 0, seconds: 0,
                    },
                  ],
                  relay_stages: [],
                },
              ],
            };
            const factsPR = exp.runFacts(prunedAndReusedView).join(" | ");
            // 5 real episodes (2 G0 + 3 G1), 0 failures (pruned must NOT be counted as 故障或中断!)
            assert(factsPR.includes("5 个回合进入比较"), factsPR);
            assert(!factsPR.includes("故障或中断"), factsPR);
            assert(factsPR.includes("早剪跳过 1 个"), factsPR);

            const boardPR = expand(exp.Scoreboard({
              view: prunedAndReusedView, catalog: baseCatalog, liveInfo: null,
            }));
            const boardText = renderText(boardPR);
            // seed has 1 episode per task (reused G1 incumbent must NOT double-count to (2)!)
            assert(boardText.includes("+0.100  (1)"), boardText);
            assert(!boardText.includes("(2)"), boardText);

            const gridPR = expand(exp.EpisodeGrid({
              view: prunedAndReusedView, round: prunedAndReusedView.rounds[1],
              catalog: baseCatalog, go: () => {}, back: {}, liveInfo: null,
            }));
            const gridText = renderText(gridPR);
            assert(gridText.includes("早剪跳过"), gridText);
            assert(!gridText.includes("pruned"), gridText);
            assert.strictEqual(findAll(gridPR, (n) => n.props?.className === "eg-bad").length, 0);

            // Stepping-stone vs strict-win relay stage rendering in RelayStagesStep & LiveIntraGenPanel
            const relayView = {
              run_id: "evo:ss-ui",
              config: { relay_stages: 2, evolver_minutes: 70 },
              rounds: [
                {
                  generation: 1,
                  incumbent: "seed00000000",
                  relay_stages: [
                    {
                      stage: 1,
                      total_stages: 2,
                      finished: true,
                      tasks: ["t0"],
                      starting: { digest: "seed00000000", label: "incumbent" },
                      leader: {
                        advanced: true, stepping_stone: true, name: "r1c", label: "g1r1c",
                        digest: "d_r1c_000000", mean_delta: 0.0023, better: 2, paired: 4,
                      },
                      candidates: [{ name: "r1c", label: "g1r1c", digest: "d_r1c_000000" }],
                      ranking: [{
                        name: "r1c", label: "g1r1c", digest: "d_r1c_000000",
                        mean_delta: 0.0023, better: 2, paired: 4, mean_score: 0.1425, beats_incumbent: false,
                      }],
                      episodes: [],
                    },
                    {
                      stage: 2,
                      total_stages: 2,
                      finished: true,
                      tasks: ["t1"],
                      starting: { digest: "d_r1c_000000", label: "g1r1c" },
                      leader: {
                        advanced: true, name: "r2a", label: "g1r2a",
                        digest: "d_r2a_000000", mean_delta: 0.0187, better: 3, paired: 4,
                      },
                      candidates: [
                        { name: "r2a", label: "g1r2a", digest: "d_r2a_000000" },
                        { name: "r2_lead", label: "g1r1c", digest: "d_r1c_000000", carried_leader: true },
                      ],
                      ranking: [
                        {
                          name: "r2a", label: "g1r2a", digest: "d_r2a_000000",
                          mean_delta: 0.0187, better: 3, paired: 4, mean_score: 0.160, beats_incumbent: true,
                        },
                        {
                          name: "r2_lead", label: "g1r1c", digest: "d_r1c_000000",
                          mean_delta: -0.010, better: 2, paired: 4, mean_score: 0.130, beats_incumbent: false,
                        },
                      ],
                      episodes: [],
                    },
                  ],
                },
              ],
            };
            const relayTree = expand(exp.RelayStagesStep({
              view: relayView, round: relayView.rounds[0], index: 0, catalog: baseCatalog, go: () => {}, back: {},
            }));
            const relayTxt = renderText(relayTree);
            assert(relayTxt.includes("踏脚石暂行晋级 g1r1c"), relayTxt);
            assert(relayTxt.includes("踏脚石晋级下段"), relayTxt);
            assert(relayTxt.includes("出发版本：上段踏脚石 g1r1c"), relayTxt);
            assert(relayTxt.includes("上段踏脚石对照"), relayTxt);
            assert(!relayTxt.includes("出发版本：上段胜出 g1r1c"), relayTxt);
            assert(relayTxt.includes("胜出 g1r2a"), relayTxt);
            assert(relayTxt.includes("晋级下段起点"), relayTxt);

            const livePanel = expand(exp.LiveIntraGenPanel({
              view: relayView,
              catalog: baseCatalog,
              go: () => {},
              liveInfo: {
                generation: 1,
                round: relayView.rounds[0],
                scored: [],
                candidates: new Map(),
              },
            }));
            const liveTxt = renderText(livePanel);
            assert(liveTxt.includes("踏脚石 g1r1c"), liveTxt);
            const goodBadges = findAll(livePanel, (n) => n.type === "b" && n.props?.className === "eg-good");
            assert.strictEqual(goodBadges.length, 1, "only strict stage win should have eg-good");
            assert(renderText(goodBadges[0]).includes("g1r2a"), renderText(goodBadges[0]));

            // NewEvolutionForm & ConfigCard auto relay_candidates reserves beam_width + 1 when beam_width > 1
            const beamRelayCat = {
              ...baseCatalog,
              suites: [{
                id: "greenhouse.wide.climate@2", title: "温室", recommended: true, repeats: 2,
                train: ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"], holdout_tasks: 2,
                gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
                signed_rank_critical: { "1": 5, "2": 3, "3": 2, "4": 2, "5": 1, "6": 1 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 4, candidates: 2, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 70, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: true, beam_width: 2, reuse_incumbent: true,
                use_prior_runs: false, relay_stages: 2, relay_batch: 0, relay_candidates: 0,
              },
            };
            resetHooks();
            const beamFormTxt = renderText(expand(exp.NewEvolutionForm({ go: () => {}, catalog: beamRelayCat })));
            // Auto relay_candidates = max(2, beam_width + 1) = 3; N<=8 relay caps finalK=1 (c=5):
            // relay eps/gen = 2*4*3 = 24, final gate (reuse_incumbent) = 8*2*1 = 16 -> total = 16 + 4*(16+24) = 176
            // evolver sessions: G1 = 1 + 2 = 3, G2..G4 = 3*(2 + 2) = 12 -> 15
            assert(beamFormTxt.includes("当前自动为 3 个并行候选"), beamFormTxt);
            assert(beamFormTxt.includes("最多 176 个回合"), beamFormTxt);
            assert(beamFormTxt.includes("15 次评审轮次"), beamFormTxt);

            // Manual under-budgeted relay_candidates=2 with beam_width=2 warns about Stage 2 carry-slot reduction
            // and computes Stage 2 as 1 branch: G1 = 1 + 1 = 2, G2..G4 = 3*(2 + 1) = 9 -> 11 sessions, 144 eps
            const manualUnderCat = {
              ...beamRelayCat,
              evolve_defaults: { ...beamRelayCat.evolve_defaults, relay_candidates: 2 },
            };
            resetHooks();
            const manualUnderTxt = renderText(expand(exp.NewEvolutionForm({ go: () => {}, catalog: manualUnderCat })));
            assert(manualUnderTxt.includes("最多 144 个回合"), manualUnderTxt);
            assert(manualUnderTxt.includes("11 次评审轮次"), manualUnderTxt);
            assert(manualUnderTxt.includes("阶段 2+ 须预留 1 槽携带上段优胜者"), manualUnderTxt);

            const cfgTxt = renderText(expand(exp.ConfigCard({
              view: {
                config: { ...beamRelayCat.evolve_defaults, suite: "greenhouse.wide.climate@2" },
                suite: beamRelayCat.suites[0],
                gates: beamRelayCat.suites[0].gates,
              },
              catalog: beamRelayCat,
              go: () => {},
            })));
            assert(cfgTxt.includes("自动 3 候选"), cfgTxt);

            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()
