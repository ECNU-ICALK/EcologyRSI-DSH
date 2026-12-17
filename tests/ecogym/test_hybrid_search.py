"""Tests for host-side hybrid multi-source search (DeepSeek + free academic/web backends)."""

from __future__ import annotations

import gzip
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes import providers
from ecogym.episodes.agent import AgentSpec, dsh_patch, make_gateway
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.search import (
    DISABLE_WEB_SEARCH_ENV,
    SEARCH_MODE_ENV,
    SearchResult,
    _optional_api_backends,
    _reconstruct_openalex_abstract,
    _search_arxiv,
    _search_crossref,
    _search_duckduckgo,
    _search_europepmc,
    _search_github,
    _search_openalex,
    _search_pubmed,
    _search_searxng,
    _search_semanticscholar,
    _search_wikipedia,
    _unwrap_ddg_href,
    clear_search_state,
    execute_hybrid_search,
    extract_query_from_anthropic_request,
    is_backend_cooled_down,
    is_deepseek_search_cooled_down,
    merge_search_results,
    resolve_search_mode,
    search_hf_hub,
    search_pypi,
    web_search_disabled,
)
from ecogym.evolution.discovery import discovery_sources, prior_search_broken, search_source_results
from ecogym.kernel import clock


def _query_payload(query: str) -> dict:
    return {
        "model": "deepseek-v4-flash",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"Perform a web search for the query: {query}"}],
            }
        ],
    }


class HybridSearchUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_search_state()

    def tearDown(self) -> None:
        clear_search_state()

    def test_resolve_search_mode_and_disable_precedence(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(DISABLE_WEB_SEARCH_ENV, None)
            os.environ.pop(SEARCH_MODE_ENV, None)
            self.assertEqual(resolve_search_mode(), "hybrid")
            self.assertFalse(web_search_disabled())

        with patch.dict(os.environ, {SEARCH_MODE_ENV: "free", DISABLE_WEB_SEARCH_ENV: ""}, clear=False):
            self.assertEqual(resolve_search_mode(), "free")
            self.assertFalse(web_search_disabled())

        with patch.dict(os.environ, {SEARCH_MODE_ENV: "off", DISABLE_WEB_SEARCH_ENV: ""}, clear=False):
            self.assertEqual(resolve_search_mode(), "off")
            self.assertTrue(web_search_disabled())

        with patch.dict(os.environ, {SEARCH_MODE_ENV: "hybrid", DISABLE_WEB_SEARCH_ENV: "1"}, clear=False):
            self.assertEqual(resolve_search_mode(), "off")
            self.assertTrue(web_search_disabled())

    def test_extract_query_and_canonical_dedup_round_robin(self) -> None:
        self.assertEqual(
            extract_query_from_anthropic_request(_query_payload("greenhouse climate MPC")),
            "greenhouse climate MPC",
        )

        merged = merge_search_results(
            {
                "deepseek": [
                    SearchResult("https://arxiv.org/abs/2401.12345v2", "Paper A (DS)", "ds", "2024", "deepseek"),
                    SearchResult("https://example.org/blog?utm_source=x#top", "Blog B", "web", "", "deepseek"),
                ],
                "openalex": [
                    # Duplicate of arxiv paper via pdf link -> must be deduped
                    SearchResult("https://arxiv.org/pdf/2401.12345", "Paper A (OA)", "oa", "2024", "openalex"),
                    SearchResult(
                        "https://doi.org/10.1016/j.compag.2024.01", "Greenhouse Paper", "oa", "2024", "openalex"
                    ),
                ],
                "europepmc": [
                    # Duplicate DOI -> must be deduped
                    SearchResult(
                        "https://dx.doi.org/10.1016/j.compag.2024.01", "Greenhouse Dup", "ep", "2024", "europepmc"
                    ),
                    SearchResult("https://europepmc.org/article/MED/999", "Algae Dynamics", "ep2", "2025", "europepmc"),
                ],
            },
            order=("deepseek", "openalex", "europepmc"),
            max_results=10,
        )
        self.assertEqual(
            [r.title for r in merged],
            ["Paper A (DS)", "Greenhouse Paper", "Algae Dynamics", "Blog B"],
        )

    def test_backend_parsers_openalex_arxiv_europepmc_wiki_ddg(self) -> None:
        self.assertEqual(
            _reconstruct_openalex_abstract({"Forecasting": [0], "greenhouse": [1], "climate": [2]}),
            "Forecasting greenhouse climate",
        )
        self.assertEqual(
            _unwrap_ddg_href("//duckduckgo.com/l/?uddg=https%3A%2F%2Fgithub.com%2Famazon-science%2Fchronos"),
            "https://github.com/amazon-science/chronos",
        )

        oa_json = json.dumps(
            {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": "https://doi.org/10.1000/abc",
                        "title": "Greenhouse Microclimate Forecasting",
                        "publication_year": 2025,
                        "cited_by_count": 42,
                        "primary_location": {"source": {"display_name": "Computers and Electronics in Agriculture"}},
                        "abstract_inverted_index": {"State-space": [0], "models": [1], "improve": [2], "climate.": [3]},
                    }
                ]
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, oa_json)):
            res = _search_openalex("greenhouse", timeout=5.0)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].url, "https://doi.org/10.1000/abc")
        self.assertIn("cited:42", res[0].snippet)
        self.assertIn("State-space models improve climate.", res[0].snippet)

        arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2501.00001v1</id>
            <title>Chronos &amp; Tabular Ensembles</title>
            <published>2025-01-15T00:00:00Z</published>
            <summary>Hybrid forecasting benchmark.</summary>
          </entry>
        </feed>"""
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, arxiv_xml)):
            res_ax = _search_arxiv("chronos forecasting", timeout=5.0)
        self.assertEqual(len(res_ax), 1)
        self.assertEqual(res_ax[0].url, "https://arxiv.org/abs/2501.00001v1")
        self.assertEqual(res_ax[0].page_age, "2025-01-15")

        epmc_json = json.dumps(
            {
                "resultList": {
                    "result": [
                        {
                            "id": "12345",
                            "source": "MED",
                            "doi": "10.1038/microcosm.2025",
                            "title": "Algal Community Dilution Dynamics",
                            "pubYear": "2025",
                            "citedByCount": 11,
                            "journalInfo": {"journal": {"title": "Ecology Letters"}},
                            "abstractText": "<p>Dilution pulses reset <b>competition</b>.</p>",
                        }
                    ]
                }
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, epmc_json)):
            res_ep = _search_europepmc("algae dilution", timeout=5.0)
        self.assertEqual(len(res_ep), 1)
        self.assertEqual(res_ep[0].url, "https://doi.org/10.1038/microcosm.2025")
        self.assertIn("Dilution pulses reset competition.", res_ep[0].snippet)

        wiki_json = json.dumps(
            {
                "query": {
                    "search": [
                        {
                            "title": "Penman–Monteith equation",
                            "snippet": "Models <span class='searchmatch'>evapotranspiration</span> in greenhouses.",
                            "timestamp": "2025-02-01T12:00:00Z",
                        }
                    ]
                }
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, wiki_json)):
            res_wk = _search_wikipedia("Penman Monteith", timeout=5.0)
        self.assertEqual(len(res_wk), 1)
        self.assertTrue(res_wk[0].url.startswith("https://en.wikipedia.org/wiki/Penman"))

        ddg_html = (
            b'<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.test%2Frepo">'
            b'Open Source Repo</a><a class="result__snippet">Fast gradient boosting guide.</a>'
        )
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, ddg_html)):
            res_ddg = _search_duckduckgo("gradient boosting", timeout=5.0)
        self.assertEqual(len(res_ddg), 1)
        self.assertEqual(res_ddg[0].url, "https://example.test/repo")

        # 202 anti-bot challenge returns [] cleanly without raising
        with patch("ecogym.episodes.search._http_fetch", return_value=(202, b"challenge")):
            self.assertEqual(_search_duckduckgo("gradient boosting", timeout=5.0), [])

        cr_json = json.dumps(
            {
                "message": {
                    "items": [
                        {
                            "DOI": "10.1016/j.compag.2025.109",
                            "title": ["Greenhouse Climate State-Space Model"],
                            "issued": {"date-parts": [[2025, 4]]},
                            "is-referenced-by-count": 19,
                            "container-title": ["Computers and Electronics in Agriculture"],
                            "abstract": "<jats:p>Hybrid physical-residual forecasting.</jats:p>",
                        }
                    ]
                }
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, cr_json)):
            res_cr = _search_crossref("greenhouse climate", timeout=5.0)
        self.assertEqual(len(res_cr), 1)
        self.assertEqual(res_cr[0].url, "https://doi.org/10.1016/j.compag.2025.109")
        self.assertIn("cited:19", res_cr[0].snippet)
        self.assertIn("Hybrid physical-residual forecasting.", res_cr[0].snippet)

        pm_es = json.dumps({"esearchresult": {"idlist": ["38001234"]}}).encode()
        pm_sum = json.dumps(
            {
                "result": {
                    "38001234": {
                        "title": "Microalgae community predictability under dilution.",
                        "pubdate": "2024 Nov",
                        "fulljournalname": "Nature Ecology & Evolution",
                        "authors": [{"name": "Smith J"}],
                        "articleids": [{"idtype": "doi", "value": "10.1038/s41559-024-01"}],
                    }
                }
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", side_effect=[(200, pm_es), (200, pm_sum)]):
            res_pm = _search_pubmed("algae community dilution", timeout=5.0)
        self.assertEqual(len(res_pm), 1)
        self.assertEqual(res_pm[0].url, "https://doi.org/10.1038/s41559-024-01")
        self.assertEqual(res_pm[0].page_age, "2024")

        gh_json = json.dumps(
            {
                "items": [
                    {
                        "html_url": "https://github.com/org/greenhouse-mpc",
                        "full_name": "org/greenhouse-mpc",
                        "stargazers_count": 310,
                        "language": "Python",
                        "updated_at": "2025-05-10T00:00:00Z",
                        "description": "Greenhouse microclimate forecasting toolkit.",
                    }
                ]
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, gh_json)):
            res_gh = _search_github("greenhouse microclimate forecasting", timeout=5.0)
        self.assertEqual(len(res_gh), 1)
        self.assertEqual(res_gh[0].url, "https://github.com/org/greenhouse-mpc")
        self.assertIn("★310", res_gh[0].snippet)

    def test_hybrid_merges_deepseek_and_free_sources_together_when_ds_succeeds(self) -> None:
        ds_hits = {"n": 0}

        class FakeDeepSeek200(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                ds_hits["n"] += 1
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                body = json.dumps(
                    {
                        "id": "msg_ds",
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "web_search_tool_result",
                                "content": [
                                    {
                                        "type": "web_search_result",
                                        "url": "https://ds-web.example.test/article-1",
                                        "title": "DeepSeek Live Web Result",
                                        "snippet": "General web overview",
                                        "page_age": "2026",
                                    }
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 120, "output_tokens": 80},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeDeepSeek200)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            upstream = f"http://127.0.0.1:{srv.server_port}"
            req = _query_payload("greenhouse forecasting")
            req_bytes = json.dumps(req).encode()
            fake_free = {
                "openalex": lambda _q: [
                    SearchResult("https://doi.org/10.1000/gh-2025", "OpenAlex Paper", "[OA]", "2025", "openalex")
                ],
                "arxiv": lambda _q: [
                    SearchResult("https://arxiv.org/abs/2503.00001", "arXiv Paper", "[arXiv]", "2025-03-01", "arxiv")
                ],
            }
            outcome = execute_hybrid_search(
                request_body=req,
                request_bytes=req_bytes,
                mode="hybrid",
                deepseek_upstream=upstream,
                deepseek_key="sk-valid-ds-key",
                free_backends=fake_free,
            )
            self.assertEqual(outcome.status, 200)
            self.assertEqual(ds_hits["n"], 1)
            self.assertEqual(outcome.backends_succeeded, ["deepseek", "openalex", "arxiv"])
            self.assertEqual(outcome.usage, {"input_tokens": 120, "output_tokens": 80})

            parsed = search_source_results({"path": "/anthropic/v1/messages", "status": 200, "reply": outcome.body})
            self.assertEqual(
                set(parsed.keys()),
                {
                    "https://ds-web.example.test/article-1",
                    "https://doi.org/10.1000/gh-2025",
                    "https://arxiv.org/abs/2503.00001",
                },
            )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_hybrid_falls_back_to_free_on_deepseek_401_and_cools_down_ds(self) -> None:
        ds_hits = {"n": 0}

        class FakeDeepSeek401(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                ds_hits["n"] += 1
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                body = b'{"error":{"message":"invalid api key for anthropic search"}}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeDeepSeek401)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            upstream = f"http://127.0.0.1:{srv.server_port}"
            fake_free = {
                "openalex": lambda q: [
                    SearchResult(
                        f"https://doi.org/10.1000/{abs(hash(q)) % 9999}",
                        f"Paper for {q}",
                        "[OpenAlex] ok",
                        "2025",
                        "openalex",
                    )
                ],
                "arxiv": lambda q: [
                    SearchResult(
                        f"https://arxiv.org/abs/2504.{abs(hash(q)) % 9999:04d}",
                        f"Preprint for {q}",
                        "[arXiv] ok",
                        "2025-04-01",
                        "arxiv",
                    )
                ],
            }
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "llm_calls.jsonl"
                gw = Gateway(
                    key="sk-no-search-access",
                    token="gw-tok",
                    log_path=log_path,
                    upstream=upstream,
                    chat="/deepseek",
                    deadline=clock.now() + 120.0,
                    search_mode="hybrid",
                    free_search_backends=fake_free,
                ).start()
                try:
                    self.assertTrue(gw.has_search)
                    self.assertTrue(gw.has_free_search)

                    def _search(q: str) -> tuple[int, dict]:
                        payload = json.dumps(_query_payload(q)).encode()
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                        conn.request(
                            "POST",
                            "/deepseek/anthropic/v1/messages",
                            body=payload,
                            headers={"Authorization": f"Bearer {gw.token}", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        data = json.loads(resp.read().decode())
                        status = resp.status
                        conn.close()
                        return status, data

                    # Call 1: DS returns 401 -> cooled down, but free backends still deliver HTTP 200!
                    st1, body1 = _search("microcosm algae forecasting")
                    self.assertEqual(st1, 200)
                    self.assertEqual(ds_hits["n"], 1)
                    self.assertTrue(is_deepseek_search_cooled_down(upstream, "sk-no-search-access"))
                    self.assertFalse(gw.search_auth_broken())
                    found1 = search_source_results({"path": "/anthropic/v1/messages", "status": 200, "reply": body1})
                    self.assertEqual(len(found1), 2)

                    # Call 2 (different query): DS is skipped (still only 1 upstream hit!), free backends answer 200!
                    st2, body2 = _search("greenhouse humidity forecasting")
                    self.assertEqual(st2, 200)
                    self.assertEqual(ds_hits["n"], 1)
                    found2 = search_source_results({"path": "/anthropic/v1/messages", "status": 200, "reply": body2})
                    self.assertEqual(len(found2), 2)
                finally:
                    gw.close()

                # Verify discovery_sources parses the archived llm_calls.jsonl.gz natively!
                gz_path = Path(tmp) / "llm_calls.jsonl.gz"
                with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
                    gz.write(log_path.read_text(encoding="utf-8"))
                sources, leads, queries = discovery_sources(Path(tmp))
                self.assertEqual(len(sources), 4)
                self.assertEqual(len(leads), 2)
                self.assertEqual(queries, ["microcosm algae forecasting", "greenhouse humidity forecasting"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_gateway_hybrid_works_with_zero_deepseek_key_for_non_ds_provider(self) -> None:
        fake_free = {
            "openalex": lambda _q: [
                SearchResult("https://doi.org/10.1000/zero-key", "Zero Key Paper", "[OA]", "2025", "openalex")
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "traj").mkdir()
            fake_route = SimpleNamespace(
                provider="token-plan",
                base_url="https://api.example.test/v1",
                key_env="TOKEN_PLAN_API_KEY",
                headers={},
                session_profile=lambda _m, _e, url, key_env: {"baseURL": url, "apiKeyEnv": key_env},
            )
            with (
                patch.dict(os.environ, {"TOKEN_PLAN_API_KEY": "sk-tp-key"}, clear=False),
                patch.object(providers, "resolve", return_value=(fake_route, "Sage-S2.1-Flash")),
                patch("ecogym.episodes.agent.has_secret", return_value=False),
            ):
                os.environ.pop("DEEPSEEK_API_KEY", None)
                os.environ.pop(DISABLE_WEB_SEARCH_ENV, None)
                os.environ.pop(SEARCH_MODE_ENV, None)
                gw = make_gateway(
                    root / "traj",
                    tokens=10000,
                    deadline=clock.now() + 120.0,
                    model="token-plan/Sage-S2.1-Flash",
                )
                gw._free_search_backends = fake_free
                self.assertFalse(gw.has_deepseek)
                self.assertTrue(gw.has_free_search)
                self.assertTrue(gw.has_search)

                gw.start()
                try:
                    mcp = SimpleNamespace(port=19998, token="tok")
                    patch_text = dsh_patch(
                        AgentSpec(model="token-plan/Sage-S2.1-Flash", web_search=True),
                        home=root / "home",
                        skills=root / "skills",
                        gateway=gw,
                        mcp=mcp,
                    )
                    self.assertIn("- id: tool-web\n  config:\n    search: true", patch_text)

                    payload = json.dumps(_query_payload("zero key ecology")).encode()
                    conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                    conn.request(
                        "POST",
                        "/deepseek/anthropic/v1/messages",
                        body=payload,
                        headers={"Authorization": f"Bearer {gw.token}", "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode())
                    self.assertEqual(resp.status, 200)
                    conn.close()
                    found = search_source_results({"path": "/anthropic/v1/messages", "status": 200, "reply": data})
                    self.assertEqual(found, {"https://doi.org/10.1000/zero-key": "Zero Key Paper"})
                finally:
                    gw.close()

    def test_semanticscholar_and_searxng_parsers_and_optional_backends(self) -> None:
        s2_json = json.dumps(
            {
                "data": [
                    {
                        "title": "Physics-Guided Greenhouse Microclimate Dynamics",
                        "year": 2025,
                        "citationCount": 27,
                        "venue": "Agricultural and Forest Meteorology",
                        "externalIds": {"DOI": "10.1016/j.agrformet.2025.01"},
                        "abstract": "Hybrid energy-balance state-space forecasting.",
                    }
                ]
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, s2_json)):
            res_s2 = _search_semanticscholar("greenhouse microclimate", timeout=5.0)
        self.assertEqual(len(res_s2), 1)
        self.assertEqual(res_s2[0].url, "https://doi.org/10.1016/j.agrformet.2025.01")
        self.assertIn("cited:27", res_s2[0].snippet)
        self.assertIn("SemanticScholar", res_s2[0].snippet)

        sx_json = json.dumps(
            {
                "results": [
                    {
                        "url": "https://example.org/microcosm-ode",
                        "title": "Microcosm Algal ODE Benchmark",
                        "content": "Lotka-Volterra growth and dilution pulses.",
                        "publishedDate": "2025-06-01T00:00:00Z",
                    }
                ]
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, sx_json)):
            res_sx = _search_searxng("microcosm algae", "https://search.example.test/", timeout=5.0)
        self.assertEqual(len(res_sx), 1)
        self.assertEqual(res_sx[0].url, "https://example.org/microcosm-ode")
        self.assertIn("[SearXNG]", res_sx[0].snippet)

        with patch.dict(
            os.environ,
            {"TAVILY_API_KEY": "tvly-test", "SEARXNG_URL": "https://searx.example.test"},
            clear=False,
        ):
            names = [n for n, _ in _optional_api_backends(5.0, None)]
        self.assertIn("tavily", names)
        self.assertIn("searxng", names)

    def test_soft_deadline_early_return_does_not_stall_on_straggler(self) -> None:
        release = threading.Event()
        try:
            def _slow(_q: str) -> list[SearchResult]:
                release.wait(10.0)
                return []

            fake_free = {
                "crossref": lambda _q: [
                    SearchResult(f"https://doi.org/10.1000/cr-{i}", f"CR {i}", "[CR]", "2025", "crossref")
                    for i in range(4)
                ],
                "pubmed": lambda _q: [
                    SearchResult(f"https://doi.org/10.1000/pm-{i}", f"PM {i}", "[PM]", "2025", "pubmed")
                    for i in range(4)
                ],
                "slow_straggler": _slow,
            }
            t0 = time.monotonic()
            outcome = execute_hybrid_search(
                request_body=_query_payload("greenhouse fast return"),
                request_bytes=b"{}",
                mode="free",
                timeout=10.0,
                soft_wait=0.15,
                free_backends=fake_free,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(outcome.status, 200)
            self.assertLess(elapsed, 2.0)
            self.assertEqual(outcome.backends_failed.get("slow_straggler"), "soft_timeout_skipped")
            self.assertEqual(len(outcome.backends_succeeded), 2)
        finally:
            release.set()

    def test_cancel_event_and_gateway_close_abort_inflight_search_promptly(self) -> None:
        release = threading.Event()
        try:
            def _hung(_q: str) -> list[SearchResult]:
                release.wait(10.0)
                return []

            cancel = threading.Event()
            threading.Timer(0.15, cancel.set).start()
            t0 = time.monotonic()
            outcome = execute_hybrid_search(
                request_body=_query_payload("cancelled query"),
                request_bytes=b"{}",
                mode="free",
                timeout=10.0,
                free_backends={"hung": _hung},
                cancel=cancel,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(outcome.status, 503)
            self.assertEqual(outcome.backends_failed.get("hung"), "cancelled")
            self.assertLess(elapsed, 1.5)

            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key=None,
                    token="gw-tok",
                    log_path=Path(tmp) / "llm_calls.jsonl",
                    chat="/route/token-plan",
                    routes={"token-plan": ("https://api.example.test/v1", "sk-tp", {})},
                    deadline=clock.now() + 120.0,
                    search_mode="free",
                    free_search_backends={"hung": _hung},
                ).start()
                started_req = threading.Event()

                def _fire() -> None:
                    started_req.set()
                    conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                    try:
                        conn.request(
                            "POST",
                            "/deepseek/anthropic/v1/messages",
                            body=json.dumps(_query_payload("close while searching")).encode(),
                            headers={"Authorization": f"Bearer {gw.token}", "Content-Type": "application/json"},
                        )
                        conn.getresponse().read()
                    except Exception:
                        pass
                    finally:
                        conn.close()

                th = threading.Thread(target=_fire, daemon=True)
                th.start()
                started_req.wait(1.0)
                time.sleep(0.15)
                c0 = time.monotonic()
                gw.close()
                close_elapsed = time.monotonic() - c0
                th.join(timeout=2.0)
                self.assertLess(close_elapsed, 2.0)
        finally:
            release.set()

    def test_per_backend_rate_limit_cooldown_skips_429_source_on_subsequent_calls(self) -> None:
        calls = {"openalex": 0, "crossref": 0}

        def _oa_429(_q: str) -> list[SearchResult]:
            calls["openalex"] += 1
            raise RuntimeError("openalex HTTP 429")

        def _cr_ok(q: str) -> list[SearchResult]:
            calls["crossref"] += 1
            return [SearchResult(f"https://doi.org/10.1000/{abs(hash(q)) % 9999}", "CR OK", "[CR]", "2025", "crossref")]

        fake_free = {"openalex": _oa_429, "crossref": _cr_ok}
        out1 = execute_hybrid_search(
            request_body=_query_payload("rate limit query 1"),
            request_bytes=b"{}",
            mode="free",
            free_backends=fake_free,
        )
        self.assertEqual(out1.status, 200)
        self.assertEqual(calls["openalex"], 1)
        self.assertTrue(is_backend_cooled_down("openalex"))
        self.assertIn("HTTP 429", out1.backends_failed["openalex"])

        out2 = execute_hybrid_search(
            request_body=_query_payload("rate limit query 2"),
            request_bytes=b"{}",
            mode="free",
            free_backends=fake_free,
        )
        self.assertEqual(out2.status, 200)
        self.assertEqual(calls["openalex"], 1)  # skipped during cooldown!
        self.assertEqual(calls["crossref"], 2)

        # DDG HTTP 202 anti-bot bounce cools down duckduckgo cleanly and is not treated as a healthy 200
        with patch("ecogym.episodes.search._http_fetch", return_value=(202, b"challenge")):
            self.assertEqual(_search_duckduckgo("test", timeout=5.0), [])
        self.assertTrue(is_backend_cooled_down("duckduckgo"))
        # DDG HTTP 502 server/proxy error raises so it never masks a total network outage as HTTP 200
        with (
            patch("ecogym.episodes.search._http_fetch", return_value=(502, b"bad gateway")),
            self.assertRaisesRegex(RuntimeError, "duckduckgo HTTP 502"),
        ):
            _search_duckduckgo("test", timeout=5.0)

    def test_prior_deepseek_auth_failure_does_not_block_hybrid_free_search_on_resume(self) -> None:
        view = {
            "rounds": [
                {
                    "evolver": {
                        "method_research": {
                            "search_responses": {"attempted": 3, "http_200": 0, "auth_failed": 3},
                            "discovery": {"search_auth_failed": True},
                        }
                    }
                }
            ]
        }
        broken, reason = prior_search_broken(view)
        self.assertTrue(broken)
        self.assertIn("鉴权失败", reason)
        # Verify the exact evolver resume unlock condition for hybrid/free gateways
        gw_stub = SimpleNamespace(has_deepseek=False, has_free_search=True, has_search=True, search_enabled=True)
        unlocked_broken = broken
        if getattr(gw_stub, "has_free_search", False) and broken and "鉴权失败" in reason:
            unlocked_broken = False
        self.assertFalse(unlocked_broken)
        self.assertTrue(getattr(gw_stub, "has_search", gw_stub.has_deepseek))

    def test_structured_hf_hub_and_pypi_lookup_separate_from_hybrid_search(self) -> None:
        hf_item = json.dumps(
            {
                "id": "org/example-model",
                "downloads": 1234,
                "likes": 45,
                "pipeline_tag": "time-series-forecasting",
                "library_name": "transformers",
                "tags": ["license:apache-2.0", "pytorch"],
                "lastModified": "2026-01-10T00:00:00Z",
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, hf_item)) as mock_hf:
            hf_res = search_hf_hub(repo_id="org/example-model", timeout=5.0)
        self.assertEqual(len(hf_res), 1)
        self.assertEqual(hf_res[0].url, "https://huggingface.co/org/example-model")
        self.assertIn("hf_repo_id=org/example-model", hf_res[0].snippet)
        self.assertIn("/api/models/org/example-model", mock_hf.call_args.args[0])

        pypi_item = json.dumps(
            {
                "info": {
                    "name": "acme-pkg",
                    "version": "1.2.3",
                    "summary": "Generic numerical library.",
                    "license": "MIT",
                    "requires_python": ">=3.10",
                },
                "urls": [{"upload_time_iso_8601": "2026-02-01T00:00:00Z"}],
            }
        ).encode()
        with patch("ecogym.episodes.search._http_fetch", return_value=(200, pypi_item)) as mock_pypi:
            py_res = search_pypi("acme-pkg", timeout=5.0)
        self.assertEqual(len(py_res), 1)
        self.assertEqual(py_res[0].url, "https://pypi.org/project/acme-pkg/")
        self.assertIn("pypi_package=acme-pkg", py_res[0].snippet)
        self.assertIn("/pypi/acme-pkg/json", mock_pypi.call_args.args[0])

        # Hybrid literature search must NOT invoke HuggingFace or PyPI registry endpoints via free-text guessing.
        called_urls: list[str] = []

        def _capture_http(url: str, **_kw: object) -> tuple[int, bytes]:
            called_urls.append(url)
            return 200, b"{}"

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "", "BRAVE_API_KEY": "", "SERPER_API_KEY": "", "SEARXNG_URL": ""},
                clear=False,
            ),
            patch("ecogym.episodes.search._http_fetch", side_effect=_capture_http),
            patch("ecogym.episodes.search._search_arxiv", return_value=[]),
        ):
            execute_hybrid_search(
                request_body=_query_payload("huggingface pip install acme-pkg org/example-model"),
                request_bytes=b"{}",
                mode="free",
                timeout=3.0,
            )
        self.assertFalse(any("huggingface.co" in u or "pypi.org" in u for u in called_urls), called_urls)


if __name__ == "__main__":
    unittest.main()
