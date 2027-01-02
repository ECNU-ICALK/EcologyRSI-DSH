"""V47 WS-B unit & integration tests:
- V47-RC-4: Discovery + Builder split telemetry & decoupled budget merge (`discovery.include_discovery`)
- V47-RC-7: Gateway concurrency-tiered TPS tracking & outlier-resistant tier calibration (`gateway.py`)
"""

from __future__ import annotations

import http.client
import http.server
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.build_colab_release import validate_core_purity

from ecogym.episodes import gateway as gw_mod
from ecogym.episodes.agent import Session, session_telemetry_dict
from ecogym.episodes.gateway import (
    COMBINED_COMPENSATION_MAX_SECONDS,
    HARD_STALL_COMPENSATION_MAX_SECONDS,
    SLOW_WAIT_COMPENSATION_MAX_SECONDS,
    STALL_COMPENSATION_MAX_SECONDS,
    THROTTLE_COMPENSATION_MAX_SECONDS,
    THROUGHPUT_TIER_HIGH,
    THROUGHPUT_TIER_LOW,
    THROUGHPUT_TIER_MED,
    Gateway,
    GatewayTimeouts,
    _concurrency_tier,
    _throughput_tracker_for,
    _ThroughputTracker,
    _UpstreamLimiter,
)
from ecogym.episodes.outcome import is_provider_starved
from ecogym.evolution.discovery import GPU_TOOL_EXTENSION_MAX_SECONDS, include_discovery
from ecogym.kernel import clock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_session(**overrides: object) -> Session:
    defaults: dict[str, object] = {
        "status": "finished",
        "exit_code": 0,
        "killed": False,
        "seconds": 100.0,
        "tokens": 10_000,
        "metered_tokens": 5_000,
        "llm_calls": 5,
        "answered_calls": 5,
        "failed_calls": 0,
        "refused_calls": 0,
        "final_text": "",
        "trajectory": {"dir": "/tmp/sess"},
        "activity": {"sessions": 1, "subagents": 0, "tool_calls": {}, "usage": {}, "web_queries": []},
    }
    defaults.update(overrides)
    return Session(**defaults)  # type: ignore[arg-type]


class TestV47RC4DiscoverySplitTelemetryAndBudgetMerge(unittest.TestCase):
    """V47-RC-4: include_discovery merges all throttle/stream/GPU fields and enforces decoupled caps."""

    def test_replay_slow_wait_plus_throttle_never_clobbers_throttle_compensation(self) -> None:
        # Exact replay of live split failure: slow=1.2s, throttle=598.8s previously wiped extended_seconds to 1.2s.
        builder = _make_session(
            seconds=2400.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=1.2,
            throttle_compensated_seconds=598.8,
            throttle_excess_seconds=598.8,
            active_stream_seconds=900.0,
            qualifying_output_tokens=15_000,
            extended_seconds=600.0,
            throttle_cap_saturated=False,
        )
        discovery = _make_session(
            seconds=607.4,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=0.0,
            throttle_compensated_seconds=0.0,
            throttle_excess_seconds=0.0,
            active_stream_seconds=120.0,
            qualifying_output_tokens=3_600,
            extended_seconds=0.0,
            throttle_cap_saturated=False,
        )

        include_discovery(builder, discovery)

        self.assertAlmostEqual(builder.seconds, 3007.4, places=1)
        self.assertAlmostEqual(builder.hard_stall_compensated_seconds, 0.0, places=1)
        self.assertAlmostEqual(builder.slow_wait_compensated_seconds, 1.2, places=1)
        self.assertAlmostEqual(builder.throttle_compensated_seconds, 598.8, places=1)
        self.assertAlmostEqual(builder.throttle_excess_seconds, 598.8, places=1)
        self.assertAlmostEqual(builder.extended_seconds, 600.0, places=1)
        self.assertAlmostEqual(builder.active_stream_seconds, 1020.0, places=1)
        self.assertEqual(builder.qualifying_output_tokens, 18_600)
        self.assertFalse(builder.throttle_cap_saturated)
        self.assertEqual(builder.activity["sessions"], 2)

    def test_replay_both_phases_throttle_merge_keeps_extended_and_throttle_in_parity(self) -> None:
        # Exact replay of live mismatch: disc_thr=152.8 + bld_thr=475.0 -> ext=627.8 != thr=475.0.
        builder = _make_session(
            seconds=1500.0,
            throttle_compensated_seconds=475.0,
            throttle_excess_seconds=475.0,
            active_stream_seconds=720.0,
            qualifying_output_tokens=11_400,
            extended_seconds=475.0,
        )
        discovery = _make_session(
            seconds=420.0,
            throttle_compensated_seconds=152.8,
            throttle_excess_seconds=152.8,
            active_stream_seconds=240.0,
            qualifying_output_tokens=3_800,
            extended_seconds=152.8,
        )

        include_discovery(builder, discovery)

        self.assertAlmostEqual(builder.throttle_compensated_seconds, 627.8, places=1)
        self.assertAlmostEqual(builder.throttle_excess_seconds, 627.8, places=1)
        self.assertAlmostEqual(builder.extended_seconds, 627.8, places=1)
        self.assertAlmostEqual(builder.active_stream_seconds, 960.0, places=1)
        self.assertEqual(builder.qualifying_output_tokens, 15_200)
        self.assertFalse(builder.throttle_cap_saturated)

    def test_decoupled_600_900_1200_caps_and_saturation_monotonicity(self) -> None:
        # 1) Hard stall + slow wait + active throttle co-occurring across Discovery + Builder:
        #    hard capped at 600, sse_rem = 1200 - 600 = 600, slow capped at 240,
        #    throttle gets remaining 360 -> total 1200.
        b_full = _make_session(
            hard_stall_compensated_seconds=400.0,
            slow_wait_compensated_seconds=200.0,
            throttle_compensated_seconds=550.0,
            throttle_excess_seconds=600.0,
            extended_seconds=1150.0,
            throttle_cap_saturated=False,
        )
        d_full = _make_session(
            hard_stall_compensated_seconds=350.0,
            slow_wait_compensated_seconds=100.0,
            throttle_compensated_seconds=250.0,
            throttle_excess_seconds=300.0,
            extended_seconds=700.0,
            throttle_cap_saturated=False,
        )
        include_discovery(b_full, d_full)
        self.assertEqual(b_full.hard_stall_compensated_seconds, HARD_STALL_COMPENSATION_MAX_SECONDS)
        self.assertEqual(b_full.slow_wait_compensated_seconds, SLOW_WAIT_COMPENSATION_MAX_SECONDS)
        self.assertEqual(b_full.throttle_compensated_seconds, 360.0)
        self.assertEqual(b_full.extended_seconds, COMBINED_COMPENSATION_MAX_SECONDS)
        self.assertEqual(b_full.throttle_excess_seconds, 900.0)
        # 900s >= 0.90*900s and > eff_throttle_cap (360s) -> saturated flips True cleanly.
        self.assertTrue(b_full.throttle_cap_saturated)

        # 2) Zero-hard-stall throttle exceeding 900s caps cleanly at 900s (not 1200s) and sets saturated=True.
        b_thr = _make_session(
            throttle_compensated_seconds=700.0,
            throttle_excess_seconds=700.0,
            extended_seconds=700.0,
            throttle_cap_saturated=False,
        )
        d_thr = _make_session(
            throttle_compensated_seconds=400.0,
            throttle_excess_seconds=400.0,
            extended_seconds=400.0,
            throttle_cap_saturated=False,
        )
        include_discovery(b_thr, d_thr)
        self.assertEqual(b_thr.hard_stall_compensated_seconds, 0.0)
        self.assertEqual(b_thr.slow_wait_compensated_seconds, 0.0)
        self.assertEqual(b_thr.throttle_compensated_seconds, THROTTLE_COMPENSATION_MAX_SECONDS)
        self.assertEqual(b_thr.extended_seconds, STALL_COMPENSATION_MAX_SECONDS)
        self.assertTrue(b_thr.throttle_cap_saturated)

        # 3) Monotonicity: hard=600 + throttle_excess=400 (< 0.90*900=810) must NOT hair-trigger saturated.
        b_mono = _make_session(
            hard_stall_compensated_seconds=600.0,
            throttle_compensated_seconds=400.0,
            throttle_excess_seconds=400.0,
            extended_seconds=1000.0,
            throttle_cap_saturated=False,
        )
        d_mono = _make_session()
        include_discovery(b_mono, d_mono)
        self.assertEqual(b_mono.hard_stall_compensated_seconds, 600.0)
        self.assertEqual(b_mono.throttle_compensated_seconds, 400.0)
        self.assertEqual(b_mono.extended_seconds, 1000.0)
        self.assertFalse(b_mono.throttle_cap_saturated)

        # 4) Explicit custom max_extended_seconds override strictly bounds combined extended_seconds.
        b_override = _make_session(hard_stall_compensated_seconds=250.0, throttle_compensated_seconds=250.0)
        d_override = _make_session(hard_stall_compensated_seconds=100.0, throttle_compensated_seconds=100.0)
        include_discovery(b_override, d_override, max_extended_seconds=400.0)
        self.assertEqual(b_override.hard_stall_compensated_seconds, 350.0)
        self.assertEqual(b_override.throttle_compensated_seconds, 50.0)
        self.assertEqual(b_override.extended_seconds, 400.0)

        # 5) max_extended_seconds=None preserves uncapped sums cleanly.
        b_uncapped = _make_session(
            hard_stall_compensated_seconds=500.0,
            slow_wait_compensated_seconds=100.0,
            throttle_compensated_seconds=700.0,
            extended_seconds=1300.0,
        )
        d_uncapped = _make_session(throttle_compensated_seconds=200.0, extended_seconds=200.0)
        include_discovery(b_uncapped, d_uncapped, max_extended_seconds=None)
        self.assertEqual(b_uncapped.throttle_compensated_seconds, 900.0)
        self.assertEqual(b_uncapped.extended_seconds, 1500.0)

    def test_gpu_tool_extension_and_auxiliary_telemetry_merge_decoupled_from_llm_caps(self) -> None:
        # Session with GPU tool telemetry inside activity dict (matching evolver.py)
        builder = _make_session(
            hard_stall_compensated_seconds=600.0,
            throttle_compensated_seconds=600.0,
            extended_seconds=1200.0,
            baseline_stream_tps=None,
            activity={
                "sessions": 1,
                "subagents": 0,
                "tool_calls": {"check_candidate": 2},
                "usage": {},
                "web_queries": [],
                "model_tool_seconds": 650.0,
                "gpu_tool_seconds": 620.0,
                "gpu_tool_extended_seconds": 600.0,
                "warmup_wait_seconds": 80.0,
            },
        )
        discovery = _make_session(
            baseline_stream_tps=28.5,
            quota_exhausted=True,
            quota_exhausted_error="402: insufficient balance",
            degenerate_aborts=1,
            sse_degenerate_aborts=1,
            pacing_hints_emitted=1,
            activity={
                "sessions": 1,
                "subagents": 0,
                "tool_calls": {"web_search": 2},
                "usage": {},
                "web_queries": ["forecasting"],
                "model_tool_seconds": 410.0,
                "gpu_tool_seconds": 400.0,
                "gpu_tool_extended_seconds": 400.0,
                "warmup_wait_seconds": 25.0,
            },
        )
        include_discovery(builder, discovery)
        self.assertEqual(builder.extended_seconds, 1200.0)
        self.assertAlmostEqual(builder.activity["model_tool_seconds"], 1060.0, places=3)
        self.assertAlmostEqual(builder.activity["gpu_tool_seconds"], 1020.0, places=3)
        # Decoupled GPU extension caps cleanly at GPU_TOOL_EXTENSION_MAX_SECONDS (900.0), untouched by LLM cap!
        self.assertAlmostEqual(builder.activity["gpu_tool_extended_seconds"], GPU_TOOL_EXTENSION_MAX_SECONDS, places=3)
        self.assertAlmostEqual(builder.activity["warmup_wait_seconds"], 105.0, places=3)
        self.assertAlmostEqual(builder.baseline_stream_tps or 0.0, 28.5, places=2)
        self.assertTrue(builder.quota_exhausted)
        self.assertIn("402", builder.quota_exhausted_error)
        self.assertEqual(builder.degenerate_aborts, 1)
        self.assertEqual(builder.sse_degenerate_aborts, 1)
        self.assertEqual(builder.pacing_hints_emitted, 1)

        proj = session_telemetry_dict(builder)
        self.assertEqual(proj["extended_seconds"], 1200.0)
        self.assertEqual(proj["throttle_compensated_seconds"], 600.0)
        self.assertAlmostEqual(proj["baseline_stream_tps"], 28.5, places=2)

        # Extended stub carrying direct gpu_tool_extended_seconds / outage_pause_seconds / local_queue_timeouts attrs
        stub_b = SimpleNamespace(
            tokens=100,
            metered_tokens=50,
            output_tokens=2000,
            qualifying_output_tokens=1500,
            llm_calls=2,
            answered_calls=2,
            failed_calls=0,
            refused_calls=0,
            local_queue_timeouts=1,
            local_queue_timeout_seconds=12.5,
            outage_pause_seconds=30.0,
            unsettled=0,
            budget_hints_emitted=0,
            noop_hints_emitted=0,
            slow_call_count=0,
            seconds=100.0,
            asleep_seconds=0.0,
            stalled_seconds=0.0,
            queued_seconds=12.5,
            lost_seconds=12.5,
            extended_seconds=200.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=0.0,
            throttle_compensated_seconds=200.0,
            throttle_excess_seconds=200.0,
            active_stream_seconds=80.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            excess_slow_wait_seconds=0.0,
            llm_wait_seconds=90.0,
            gpu_tool_extended_seconds=350.0,
            throttle_cap_saturated=False,
            trajectory={},
            activity={},
        )
        stub_d = SimpleNamespace(
            tokens=40,
            metered_tokens=20,
            output_tokens=800,
            qualifying_output_tokens=700,
            llm_calls=1,
            answered_calls=1,
            failed_calls=0,
            refused_calls=0,
            local_queue_timeouts=2,
            local_queue_timeout_seconds=7.5,
            outage_pause_seconds=15.0,
            unsettled=0,
            budget_hints_emitted=0,
            noop_hints_emitted=0,
            slow_call_count=0,
            seconds=50.0,
            asleep_seconds=0.0,
            stalled_seconds=0.0,
            queued_seconds=7.5,
            lost_seconds=7.5,
            extended_seconds=100.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=0.0,
            throttle_compensated_seconds=100.0,
            throttle_excess_seconds=100.0,
            active_stream_seconds=40.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            excess_slow_wait_seconds=0.0,
            llm_wait_seconds=45.0,
            gpu_tool_extended_seconds=700.0,
            throttle_cap_saturated=False,
            trajectory={},
            activity={},
        )
        # Even if max_extended_seconds=0.0 zeroes LLM compensation, decoupled gpu_tool_extended_seconds stays intact!
        include_discovery(stub_b, stub_d, max_extended_seconds=0.0)
        self.assertEqual(stub_b.extended_seconds, 0.0)
        self.assertEqual(stub_b.throttle_compensated_seconds, 0.0)
        self.assertEqual(stub_b.gpu_tool_extended_seconds, GPU_TOOL_EXTENSION_MAX_SECONDS)
        self.assertEqual(stub_b.output_tokens, 2800)
        self.assertEqual(stub_b.qualifying_output_tokens, 2200)
        self.assertEqual(stub_b.local_queue_timeouts, 3)
        self.assertAlmostEqual(stub_b.local_queue_timeout_seconds, 20.0, places=1)
        self.assertAlmostEqual(stub_b.outage_pause_seconds, 45.0, places=1)
        self.assertAlmostEqual(stub_b.active_stream_seconds, 120.0, places=1)

    def test_legacy_unsplit_sessions_preserve_joint_cap(self) -> None:
        builder_legacy = _make_session(extended_seconds=800.0)
        disc_legacy = _make_session(extended_seconds=350.0)
        include_discovery(builder_legacy, disc_legacy)
        self.assertEqual(builder_legacy.extended_seconds, STALL_COMPENSATION_MAX_SECONDS)


class TestV47RC7GatewayConcurrencyTieredTpsTracking(unittest.TestCase):
    """V47-RC-7: Concurrency-tiered throughput calibration prevents low-c evolvers from poisoning high-c waves."""

    def test_concurrency_tier_boundaries(self) -> None:
        for val in (None, 0, -2, 1, 2, 2.4, "low", "LOW", "invalid", float("nan")):
            self.assertEqual(_concurrency_tier(val), THROUGHPUT_TIER_LOW, f"failed for {val!r}")
        for val in (2.5, 3, 4, 5, 6, 6.4, "med", "MED"):
            self.assertEqual(_concurrency_tier(val), THROUGHPUT_TIER_MED, f"failed for {val!r}")
        for val in (6.5, 7, 8, 12, 16, 32, "high", "HIGH"):
            self.assertEqual(_concurrency_tier(val), THROUGHPUT_TIER_HIGH, f"failed for {val!r}")

    def test_low_concurrency_evolvers_do_not_poison_high_concurrency_episode_waves(self) -> None:
        pool = ("https", f"v47-tier-iso-{id(self)}.local", 443, "")
        model = "v47-tiered-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 2000.0
            base_budget = 1800.0

            # Phase 1: Low-concurrency evolver (c=1..2) runs 20 fast calls at 38.5 tok/s
            gw_evo = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "evo.jsonl",
                deadline=t0 + base_budget,
                model_ref=model,
            )
            GatewayTimeouts().apply(gw_evo, base_budget=base_budget)
            try:
                for i in range(20):
                    gw_evo.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "evolve"}},
                            "usage": {"completion_tokens": 1925, "total_tokens": 4000},
                            "seconds": 52.0,
                            "upstream_seconds": 52.0,
                            "first_byte_seconds": 2.0,  # 1925 / 50 = 38.5 tok/s
                        },
                        started=t0 + i * 55.0,
                        ended=t0 + i * 55.0 + 52.0,
                        pool_key=pool,
                        active_concurrency=1 if i < 15 else 2,
                    )
                self.assertEqual(gw_evo.throughput_concurrency_tier, THROUGHPUT_TIER_LOW)
                self.assertAlmostEqual(gw_evo.baseline_stream_tps or 0.0, 38.5, places=1)
                self.assertEqual(gw_evo.throttle_excess_seconds, 0.0)
            finally:
                gw_evo.close()

            # Phase 2: High-concurrency episode wave (c=16) runs 25 healthy calls at 15.5..20.1 tok/s (med ~18.0)
            gw_ep = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "ep_high.jsonl",
                deadline=t0 + base_budget,
                model_ref=model,
            )
            GatewayTimeouts().apply(gw_ep, base_budget=base_budget)
            healthy_c16_speeds = [
                17.9, 18.4, 16.2, 19.8, 17.5, 18.1, 16.8, 19.2, 17.9, 20.1,
                15.8, 18.6, 17.4, 19.0, 18.0, 16.5, 18.9, 17.7, 19.5, 18.2,
                17.1, 18.5, 16.9, 19.1, 17.8,
            ]
            try:
                for i, spd in enumerate(healthy_c16_speeds):
                    tokens = 1440
                    active_s = tokens / spd
                    gw_ep.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": f"step {i}"}},
                            "usage": {"completion_tokens": tokens, "total_tokens": 3500},
                            "seconds": active_s + 2.0,
                            "upstream_seconds": active_s + 2.0,
                            "first_byte_seconds": 2.0,
                        },
                        started=t0 + i * 90.0,
                        ended=t0 + i * 90.0 + active_s + 2.0,
                        pool_key=pool,
                        active_concurrency=16,
                    )
                ep_dict = gw_ep.to_dict()
                self.assertEqual(ep_dict["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
                self.assertGreaterEqual(ep_dict["baseline_stream_tps"], 16.0)
                self.assertLessEqual(ep_dict["baseline_stream_tps"], 20.5)
                # ZERO false throttle compensation & ZERO false saturation!
                self.assertEqual(ep_dict["throttle_excess_seconds"], 0.0)
                self.assertEqual(ep_dict["throttle_compensated_seconds"], 0.0)
                self.assertFalse(ep_dict["throttle_cap_saturated"])

                # Phase 3: Genuine upstream slowdown in c=16 down to 7.0 tok/s (< 0.75 * 18 = 13.5) DOES compensate!
                for j in range(5):
                    gw_ep.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": f"slow {j}"}},
                            "usage": {"completion_tokens": 1050, "total_tokens": 3500},
                            "seconds": 152.0,
                            "upstream_seconds": 152.0,
                            "first_byte_seconds": 2.0,  # 1050 / 150 = 7.0 tok/s
                        },
                        started=t0 + 2500.0 + j * 160.0,
                        ended=t0 + 2500.0 + j * 160.0 + 152.0,
                        pool_key=pool,
                        active_concurrency=16,
                    )
                self.assertGreater(gw_ep.throttle_excess_seconds, 300.0)
                self.assertGreater(gw_ep.throttle_compensated_seconds(include_ongoing=False), 300.0)
                # Anchor remains at ~18 tok/s despite slowdown
                self.assertGreaterEqual(gw_ep.baseline_stream_tps or 0.0, 17.0)
            finally:
                gw_ep.close()

            # Phase 4: Medium-concurrency wave (c=4) calibrates independently at ~26.0 tok/s
            gw_med = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "med.jsonl",
                deadline=t0 + base_budget,
                model_ref=model,
            )
            GatewayTimeouts().apply(gw_med, base_budget=base_budget)
            try:
                for i in range(12):
                    gw_med.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "med"}},
                            "usage": {"completion_tokens": 1300},
                            "seconds": 52.0,
                            "upstream_seconds": 52.0,
                            "first_byte_seconds": 2.0,  # 26.0 tok/s
                        },
                        started=t0 + i * 60.0,
                        ended=t0 + i * 60.0 + 52.0,
                        pool_key=pool,
                        active_concurrency=4,
                    )
                self.assertEqual(gw_med.throughput_concurrency_tier, THROUGHPUT_TIER_MED)
                self.assertAlmostEqual(gw_med.baseline_stream_tps or 0.0, 26.0, places=1)
                self.assertEqual(gw_med.throttle_excess_seconds, 0.0)
            finally:
                gw_med.close()

            # Verify low-tier tracker remained completely intact at 38.5 tok/s
            low_tr = _throughput_tracker_for(pool, model, THROUGHPUT_TIER_LOW)
            med_tr = _throughput_tracker_for(pool, model, THROUGHPUT_TIER_MED)
            high_tr = _throughput_tracker_for(pool, model, THROUGHPUT_TIER_HIGH)
            self.assertAlmostEqual(low_tr.reference_tps() or 0.0, 38.5, places=1)
            self.assertAlmostEqual(med_tr.reference_tps() or 0.0, 26.0, places=1)
            self.assertLessEqual(high_tr.reference_tps() or 99.0, 20.5)

    def test_within_tier_outlier_burst_resistance_and_sustained_adaptation(self) -> None:
        # 1) Early lucky burst (6 calls at 58 tok/s + 14 steady at 18.5 tok/s) must NOT latch 58 tok/s!
        tr_early = _ThroughputTracker()
        for _ in range(6):
            tr_early.observe(58.0)
        for _ in range(14):
            tr_early.observe(18.5)
        ref_early = tr_early.reference_tps()
        self.assertIsNotNone(ref_early)
        assert ref_early is not None
        self.assertLessEqual(ref_early, 23.0)
        self.assertGreater(18.5, 0.75 * ref_early)

        # 2) Mid-run lucky pocket (10 calls at 48 tok/s after 50 steady at 18.5 tok/s) must NOT ratchet!
        tr_mid = _ThroughputTracker()
        for _ in range(50):
            tr_mid.observe(18.5)
        self.assertAlmostEqual(tr_mid.reference_tps() or 0.0, 18.5, places=1)
        for _ in range(10):
            tr_mid.observe(48.0)
        self.assertAlmostEqual(tr_mid.reference_tps() or 0.0, 18.5, places=1)

        # 3) Genuine sustained upward speed improvement (40 steady calls at 32.0 tok/s) adapts cleanly!
        for _ in range(40):
            tr_mid.observe(32.0)
        self.assertAlmostEqual(tr_mid.reference_tps() or 0.0, 32.0, places=1)

        # 4) Stationary noisy healthy stream (200 calls in 15.5..22.0) never ratchets into false throttling!
        tr_noisy = _ThroughputTracker()
        samples = [18.5 + 3.0 * math.sin(i * 1.7) for i in range(200)]
        for v in samples:
            tr_noisy.observe(v)
        ref_noisy = tr_noisy.reference_tps()
        self.assertIsNotNone(ref_noisy)
        assert ref_noisy is not None
        self.assertLessEqual(ref_noisy, 20.5)
        false_throttles = sum(1 for v in samples if v < 0.75 * ref_noisy)
        self.assertEqual(false_throttles, 0)

        # 5) Confirmed healthy baseline (12 calls at 44 tok/s) stays anchored through 500 degraded calls at 12 tok/s!
        tr_deg = _ThroughputTracker()
        for _ in range(12):
            tr_deg.observe(44.0)
        for _ in range(500):
            tr_deg.observe(12.0)
        self.assertAlmostEqual(tr_deg.reference_tps() or 0.0, 44.0, places=1)

    def test_dominant_tier_protects_session_baseline_from_trailing_solo_wrapup_call(self) -> None:
        pool = ("https", f"v47-dom-tier-{id(self)}.local", 443, "")
        model = "v47-dom-model"
        # Pre-calibrate low tier at 38 tok/s and high tier at 18 tok/s
        low_tr = _throughput_tracker_for(pool, model, THROUGHPUT_TIER_LOW)
        high_tr = _throughput_tracker_for(pool, model, THROUGHPUT_TIER_HIGH)
        for _ in range(15):
            low_tr.observe(38.0)
            high_tr.observe(18.0)

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 1000.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "dom.jsonl",
                deadline=t0 + 1800.0,
                model_ref=model,
            )
            try:
                # 15 calls (600s active stream) during high-concurrency wave at 18 tok/s
                for i in range(15):
                    gw.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": f"wave {i}"}},
                            "usage": {"completion_tokens": 720},
                            "seconds": 42.0,
                            "upstream_seconds": 42.0,
                            "first_byte_seconds": 2.0,
                        },
                        started=t0 + i * 45.0,
                        ended=t0 + i * 45.0 + 42.0,
                        pool_key=pool,
                        active_concurrency=16,
                    )
                # 1 brief trailing solo wrap-up call (10s active stream) after peers finished
                gw.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "submit"}},
                        "usage": {"completion_tokens": 380},
                        "seconds": 12.0,
                        "upstream_seconds": 12.0,
                        "first_byte_seconds": 2.0,
                    },
                    started=t0 + 700.0,
                    ended=t0 + 712.0,
                    pool_key=pool,
                    active_concurrency=1,
                )
                gdict = gw.to_dict()
                # Dominant tier is HIGH (600s >> 10s), so baseline_stream_tps stays 18.0 (not 38.0!)
                self.assertEqual(gdict["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
                self.assertAlmostEqual(gdict["baseline_stream_tps"], 18.0, places=1)
                self.assertFalse(
                    is_provider_starved({**gdict, "status": "timeout", "local_evaluations": 3}, budget_seconds=1800.0)
                )
            finally:
                gw.close()

    def test_upstream_limiter_time_weighted_mean_inflight_and_live_http_wave_bucketing(self) -> None:
        # 1) Exact time-weighted mean_inflight_during on deterministic clock
        now = [100.0]
        lim = _UpstreamLimiter(max_inflight=16, min_inflight=4, clock_fn=lambda: now[0])
        self.assertEqual(lim.acquire_status(lambda: False), "acquired")
        now[0] = 100.5
        for _ in range(15):
            self.assertEqual(lim.acquire_status(lambda: False), "acquired")
        now[0] = 140.5
        # 0.5s at inflight=1 + 40.0s at inflight=16 -> mean = (0.5 + 640) / 40.5 = 15.8148
        mean_c = lim.mean_inflight_during(100.0, 140.5)
        self.assertGreater(mean_c, 15.5)
        self.assertEqual(_concurrency_tier(mean_c), THROUGHPUT_TIER_HIGH)
        for _ in range(16):
            lim.release(ok=True, now=140.5)

        # 2) End-to-end live loopback HTTP server: c=1 solo calls vs c=8 concurrent wave use separate tiers!
        wave_size = 8
        wave_barrier = threading.Barrier(wave_size)
        mode = {"wave": False}

        class _MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                is_wave = mode["wave"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk1 = (
                    b'data: {"id":"chatcmpl-v47","model":"v47-http-model",'
                    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"hi "}}]}\n\n'
                )
                self.wfile.write(chunk1)
                self.wfile.flush()
                if is_wave:
                    wave_barrier.wait(timeout=5.0)
                    time.sleep(0.15)
                    tokens = 400
                else:
                    time.sleep(0.06)
                    tokens = 1200
                chunk2 = (
                    "data: "
                    + json.dumps(
                        {
                            "id": "chatcmpl-v47",
                            "model": "v47-http-model",
                            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": tokens, "total_tokens": 100 + tokens},
                        }
                    )
                    + "\n\ndata: [DONE]\n\n"
                ).encode("utf-8")
                self.wfile.write(chunk2)
                self.wfile.flush()

        class _WaveUpstreamServer(http.server.ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 64

        upstream = _WaveUpstreamServer(("127.0.0.1", 0), _MockUpstream)
        uport = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "http_tier.jsonl",
                    upstream=f"http://127.0.0.1:{uport}",
                    model_ref="v47-http-model",
                ).start()
                try:
                    def _send_one() -> int:
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10.0)
                        try:
                            body = json.dumps(
                                {"model": "v47-http-model", "messages": [{"role": "user", "content": "hi"}]}
                            )
                            conn.request(
                                "POST",
                                "/deepseek/chat/completions",
                                body=body.encode("utf-8"),
                                headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                            )
                            resp = conn.getresponse()
                            resp.read()
                            return resp.status
                        finally:
                            conn.close()

                    # Use small THROUGHPUT_MIN_ACTIVE_SECONDS so fast unit-test HTTP calls qualify cleanly
                    with patch.object(gw_mod, "THROUGHPUT_MIN_ACTIVE_SECONDS", 0.02):
                        # 1) 2 solo calls (c=1) -> recorded with active_concurrency ~1.0, tier="low"
                        for _ in range(2):
                            self.assertEqual(_send_one(), 200)

                        # 2) 8 simultaneous wave calls (c=8) -> recorded with active_concurrency >= 7, tier="high"
                        mode["wave"] = True
                        statuses: list[int] = []
                        st_lock = threading.Lock()

                        def _worker() -> None:
                            code = _send_one()
                            with st_lock:
                                statuses.append(code)

                        threads = [threading.Thread(target=_worker) for _ in range(wave_size)]
                        for th in threads:
                            th.start()
                        for th in threads:
                            th.join(timeout=10.0)
                        self.assertEqual(statuses, [200] * wave_size)
                finally:
                    gw.close()

                entries = [
                    json.loads(line)
                    for line in (Path(tmp) / "http_tier.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(entries), 2 + wave_size)
                solo_entries = entries[:2]
                wave_entries = entries[2:]
                for ent in solo_entries:
                    self.assertLessEqual(float(ent["active_concurrency"]), 2.0)
                    self.assertEqual(ent["throughput_concurrency_tier"], THROUGHPUT_TIER_LOW)
                for ent in wave_entries:
                    self.assertGreaterEqual(float(ent["active_concurrency"]), 7.0)
                    self.assertEqual(ent["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_live_limiter_inflight_drives_tier_when_active_concurrency_omitted(self) -> None:
        pool = ("https", f"v47-live-lim-{id(self)}.local", 443, "")
        model = "v47-live-lim-model"
        lim = _UpstreamLimiter(max_inflight=16, min_inflight=4)
        lim.inflight = 10
        with gw_mod._LIMITERS_LOCK:
            gw_mod._UPSTREAM_LIMITERS[pool] = lim
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t0 = clock.now() - 200.0
                gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "lim.jsonl", model_ref=model)
                try:
                    for i in range(10):
                        gw.record(
                            {
                                "status": 200,
                                "model": model,
                                "reply": {"message": {"content": "wave"}},
                                "usage": {"completion_tokens": 900},
                                "seconds": 52.0,
                                "upstream_seconds": 52.0,
                                "first_byte_seconds": 2.0,  # 18.0 tok/s
                            },
                            started=t0 + i * 55.0,
                            ended=t0 + i * 55.0 + 52.0,
                            pool_key=pool,
                        )
                    self.assertEqual(gw.throughput_concurrency_tier, THROUGHPUT_TIER_HIGH)
                    self.assertAlmostEqual(gw.baseline_stream_tps or 0.0, 18.0, places=1)
                    self.assertEqual(_throughput_tracker_for(pool, model, THROUGHPUT_TIER_LOW).count, 0)
                    self.assertEqual(_throughput_tracker_for(pool, model, THROUGHPUT_TIER_HIGH).count, 10)
                finally:
                    gw.close()
        finally:
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS.pop(pool, None)

    def test_core_purity_zero_violations(self) -> None:
        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
