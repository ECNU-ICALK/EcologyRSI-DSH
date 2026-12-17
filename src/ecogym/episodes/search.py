"""Host-side hybrid multi-source web & academic literature search for ``ecogym``.

Intercepts DSH's Anthropic-compatible ``/deepseek/anthropic/v1/messages`` search requests inside
the host ``Gateway`` so every agent (Mode A & Mode B; independent discovery, evolver, and inner-loop
episodes) gets reliable, sandbox-isolated multi-source search with zero changes to DSH:

- ``hybrid`` (default): runs DeepSeek native search (when a valid key is configured and not
  auth-broken) **in parallel** with 9 free zero-key open academic, code & web backends (CrossRef,
  OpenAlex, Semantic Scholar, arXiv, PubMed, Europe PMC, GitHub, Wikipedia, best-effort DuckDuckGo)
  plus any optional web search API keys (``TAVILY_API_KEY``, ``BRAVE_API_KEY``, ``SERPER_API_KEY``,
  ``SEARXNG_URL``) and polite-pool rate-boost keys (``OPENALEX_API_KEY``,
  ``SEMANTIC_SCHOLAR_API_KEY``, ``NCBI_API_KEY``, ``GITHUB_TOKEN``), then deduplicates and
  round-robin merges all sources into a standard Anthropic ``web_search_tool_result`` payload.
  If DeepSeek has no key or returns HTTP 401/403, it is process-wide circuit-broken for 30 minutes
  while the free sources immediately answer with HTTP 200 (zero interruption).
- ``free``: skips DeepSeek upstream and queries only the free multi-source (+ optional key) pool.
- ``deepseek``: legacy upstream-only pass-through to DeepSeek search.
- ``off``: disables web search completely (also triggered by ``ECOGYM_DISABLE_WEB_SEARCH=1``).
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import html
import http.client
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

SEARCH_MODE_ENV = "ECOGYM_SEARCH_MODE"
DISABLE_WEB_SEARCH_ENV = "ECOGYM_DISABLE_WEB_SEARCH"
SEARCH_MODES = ("hybrid", "free", "deepseek", "off")

DEFAULT_MAX_RESULTS = 12
PER_BACKEND_TIMEOUT = 10.0
DDG_TIMEOUT = 6.0
SOFT_WAIT_SECONDS = 4.5
DEEPSEEK_SOFT_GRACE_SECONDS = 8.0
DEEPSEEK_AUTH_COOLDOWN_SECONDS = 1800.0
BACKEND_RATE_LIMIT_COOLDOWN_SECONDS = 180.0
ARXIV_MIN_INTERVAL_SECONDS = 3.0
CACHE_TTL_SECONDS = 1800.0
CACHE_MAX_ENTRIES = 128

_USER_AGENT = "ecogym-hybrid-search/0.6 (+https://github.com/EcologyRSI-DSH; mailto:ecogym@example.org)"
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "using", "based", "into",
        "over", "under", "between", "through", "about", "what", "how", "recent", "best",
        "method", "methods", "approach", "approaches", "study", "paper", "papers", "model", "models",
    }
)
_MODEL_HUB_GENERIC_TOKENS = frozenset(
    {
        "time", "series", "time-series", "forecast", "forecasting", "prediction", "predict",
        "multivariate", "univariate", "covariate", "covariates", "exogenous", "foundation",
        "pretrained", "pre-trained", "open", "source", "opensource", "open-source", "python",
        "pytorch", "huggingface", "hugging", "face", "pypi", "pip", "install", "package",
        "packages", "library", "libraries", "github", "repo", "repository", "weights",
        "checkpoint", "checkpoints", "zero", "shot", "zeroshot", "zero-shot", "neural",
        "deep", "learning", "transformer", "transformers", "tabular",
        "regression", "regressor", "classification", "classifier",
        "climate", "control", "dynamics", "benchmark", "evaluation",
        "comparison", "survey", "review", "code", "implementation", "framework", "sdk", "onnx",
    }
)
_HF_REPO_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9][A-Za-z0-9_-]{1,59}/[A-Za-z0-9][A-Za-z0-9_.-]{0,79}[A-Za-z0-9_])"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)
_HF_EXPLICIT_REPO_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:hf_repo_id|hf_repo|huggingface_repo|repo_id|hf)\s*[:=]\s*[\"'`]?"
    r"([A-Za-z0-9][A-Za-z0-9_-]{1,59}/[A-Za-z0-9][A-Za-z0-9_.-]{0,79}[A-Za-z0-9_])"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])[\"'`]?",
    re.IGNORECASE,
)
_URL_OR_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_@.-])(?:https?://)?(?:www\.)?"
    r"([A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+)"
    r"(/[A-Za-z0-9._~:/?#@!$&*+,;=%-]*)?",
    re.IGNORECASE,
)
_HF_HOSTS = frozenset({"huggingface.co", "hf.co"})
_CODE_HOSTS = frozenset({"github.com", "gitlab.com", "bitbucket.org"})
_PYPI_HOSTS = frozenset({"pypi.org"})
_NON_MODEL_TLDS = frozenset(
    {
        "com", "org", "net", "io", "ai", "co", "edu", "gov", "dev", "app", "ac",
        "uk", "de", "cn", "fr", "jp", "ch", "ca", "au", "nl", "se", "eu", "info", "me", "tv",
        "press", "science", "xyz", "cc", "gg",
    }
)
_HF_NON_REPO_PREFIXES = frozenset(
    {
        "datasets", "spaces", "docs", "blog", "papers", "models", "organizations",
        "pricing", "join", "login", "settings", "tasks", "api", "collections", "posts",
    }
)
_CODE_HOST_NON_REPO_PREFIXES = frozenset(
    {
        "topics", "search", "explore", "marketplace", "sponsors", "features", "pricing",
        "orgs", "users", "settings", "login", "signup", "about", "blog", "issues", "pulls",
    }
)
_HF_HUB_MENTION_RE = re.compile(
    r"\b(?:huggingface|hugging\s+face|hf|model\s+hub)\b",
    re.IGNORECASE,
)
_HF_INTENT_RE = re.compile(
    r"\b(?:huggingface|hf|pretrained|pre-trained|foundation|checkpoint|checkpoints|weights|"
    r"zero[- ]?shot|onnx|pytorch|transformers|model\s+hub|open[- ]?source|tsfm|pypi|package|packages)\b",
    re.IGNORECASE,
)
_HF_TS_QUERY_RE = re.compile(
    r"\b(?:time[- ]?series|forecast(?:ing|er|s)?|temporal|multivariate|univariate|tsfm)\b",
    re.IGNORECASE,
)
_HF_TABULAR_QUERY_RE = re.compile(
    r"\b(?:tabular\s+regression|tabular\s+foundation|tabular\s+model)\b",
    re.IGNORECASE,
)
_HF_MISMATCHED_MODALITIES = frozenset(
    {
        "text-generation", "text2text-generation", "image-text-to-text", "text-to-image",
        "image-to-image", "text-to-video", "automatic-speech-recognition", "text-to-speech",
        "audio-classification", "object-detection", "image-classification", "image-segmentation",
    }
)
_PYPI_INTENT_RE = re.compile(
    r"\b(?:pypi|pip|python|package|packages|library|libraries|install|framework|sdk|wheel|pytorch|onnx|github|repo|huggingface)\b",
    re.IGNORECASE,
)
_PYPI_EXPLICIT_PKG_RE = re.compile(
    r"\b(?:pip\s+install|pypi(?:\s+package)?|install\s+package)\s+([A-Za-z][A-Za-z0-9._-]{1,50})\b",
    re.IGNORECASE,
)
_PYPI_WRAPPER_TOKENS = frozenset(
    {
        "pypi", "pip", "python", "package", "packages", "library", "libraries", "install",
        "framework", "sdk", "wheel", "github", "repo", "repository", "huggingface", "hugging",
        "face", "open", "source", "opensource", "code", "implementation", "onnx", "pytorch",
        "time", "http", "https", "www", "com", "org",
    }
)
_PYPI_ML_QUERY_RE = re.compile(
    r"\b(?:forecast(?:ing|er|s)?|regress(?:ion|or)?|tabular|neural|deep|foundation|pretrained|"
    r"pre-trained|boosting|monoton(?:e|ic|icity)?|series|covariate|covariates|transformer|"
    r"multivariate|univariate|machine\s+learning|differential|ode|tsfm)\b",
    re.IGNORECASE,
)
_PYPI_ML_METADATA_RE = re.compile(
    r"(?:scientific/engineering|artificial intelligence|machine learning|deep learning|"
    r"gradient boosting|decision tree|neural network|time[- ]series|forecast(?:ing|er)?|"
    r"differential equation|state[- ]space|regression|tabular|econometric|statistical)",
    re.IGNORECASE,
)
_PYPI_TOKEN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9._-]{2,40})\b")
_DDG_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_QUERY_PREFIX_RE = re.compile(r"(?:query|for)\s*[:：]\s*(.+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", re.IGNORECASE)
_DOI_PATH_RE = re.compile(r"(?:^https?://(?:dx\.)?doi\.org/|^doi:\s*)(10\.\d{4,9}/\S+)", re.IGNORECASE)
_DDG_LINK_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'<(?:a|div|span)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)


def web_search_disabled() -> bool:
    """True when ``ECOGYM_DISABLE_WEB_SEARCH`` is truthy or ``ECOGYM_SEARCH_MODE=off``."""

    raw_disable = (os.environ.get(DISABLE_WEB_SEARCH_ENV) or "").strip().lower()
    if raw_disable in ("1", "true", "yes", "on"):
        return True
    raw_mode = (os.environ.get(SEARCH_MODE_ENV) or "").strip().lower()
    return raw_mode in ("off", "none", "disabled", "false", "0")


def resolve_search_mode(explicit: str | None = None) -> str:
    """Resolve active search mode (``hybrid``, ``free``, ``deepseek``, or ``off``)."""

    if explicit is not None:
        cleaned = explicit.strip().lower()
        if cleaned in ("off", "none", "disabled", "false", "0"):
            return "off"
        if cleaned in SEARCH_MODES:
            return cleaned
    if web_search_disabled():
        return "off"
    raw = (os.environ.get(SEARCH_MODE_ENV) or "").strip().lower()
    if raw in SEARCH_MODES:
        return raw
    return "hybrid"


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    snippet: str = ""
    page_age: str = ""
    backend: str = ""


@dataclass
class HybridSearchOutcome:
    status: int
    body: dict[str, Any]
    query: str
    mode: str
    backends_succeeded: list[str]
    backends_failed: dict[str, str]
    backend_counts: dict[str, int]
    deepseek_status: int | None = None
    deepseek_auth_failed: bool = False
    deepseek_skipped_cooldown: bool = False
    cached: bool = False
    usage: dict[str, Any] | None = None


_DS_COOLDOWN_LOCK = threading.Lock()
_DS_AUTH_BROKEN_UNTIL: dict[str, float] = {}
_BACKEND_COOLDOWN_UNTIL: dict[str, float] = {}
_ARXIV_PACE_LOCK = threading.Lock()
_ARXIV_LAST_CALL = 0.0

_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: collections.OrderedDict[tuple[str, bool, str, int], tuple[float, HybridSearchOutcome]] = (
    collections.OrderedDict()
)


def _ds_cred_fingerprint(upstream_url: str, key: str) -> str:
    return hashlib.sha256(f"{upstream_url}|{key}".encode()).hexdigest()[:16]


def _is_cooled_down(table: dict[str, float], key: str, *, now: float | None = None) -> bool:
    ts = time.monotonic() if now is None else now
    with _DS_COOLDOWN_LOCK:
        until = table.get(key)
        if until is None:
            return False
        if ts >= until:
            table.pop(key, None)
            return False
        return True


def _set_cooldown(table: dict[str, float], key: str, cooldown: float, *, now: float | None = None) -> None:
    ts = time.monotonic() if now is None else now
    with _DS_COOLDOWN_LOCK:
        table[key] = ts + max(1.0, float(cooldown))


def is_deepseek_search_cooled_down(upstream_url: str, key: str, *, now: float | None = None) -> bool:
    return _is_cooled_down(_DS_AUTH_BROKEN_UNTIL, _ds_cred_fingerprint(upstream_url, key), now=now)


def mark_deepseek_search_auth_broken(
    upstream_url: str,
    key: str,
    *,
    cooldown: float = DEEPSEEK_AUTH_COOLDOWN_SECONDS,
    now: float | None = None,
) -> None:
    _set_cooldown(_DS_AUTH_BROKEN_UNTIL, _ds_cred_fingerprint(upstream_url, key), cooldown, now=now)


def is_backend_cooled_down(backend: str, *, now: float | None = None) -> bool:
    return _is_cooled_down(_BACKEND_COOLDOWN_UNTIL, backend, now=now)


def mark_backend_rate_limited(
    backend: str,
    *,
    cooldown: float = BACKEND_RATE_LIMIT_COOLDOWN_SECONDS,
    now: float | None = None,
) -> None:
    _set_cooldown(_BACKEND_COOLDOWN_UNTIL, backend, cooldown, now=now)


def clear_search_state() -> None:
    """Clear process-level search cache, backend cooldowns, and DeepSeek auth cooldown (intended for tests)."""

    global _ARXIV_LAST_CALL
    with _DS_COOLDOWN_LOCK:
        _DS_AUTH_BROKEN_UNTIL.clear()
        _BACKEND_COOLDOWN_UNTIL.clear()
    with _ARXIV_PACE_LOCK:
        _ARXIV_LAST_CALL = 0.0
    with _CACHE_LOCK:
        _SEARCH_CACHE.clear()


def extract_query_from_anthropic_request(request: Any) -> str:
    """Extract the search query string from an Anthropic Messages request body."""

    if not isinstance(request, Mapping):
        return ""
    messages = request.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role", "user") != "user":
            continue
        content = message.get("content")
        blocks = [content] if isinstance(content, str) else content if isinstance(content, list) else []
        for block in blocks:
            text = block if isinstance(block, str) else block.get("text") if isinstance(block, Mapping) else None
            if isinstance(text, str) and text.strip():
                matched = _QUERY_PREFIX_RE.search(text)
                raw_q = matched.group(1) if matched else text
                return _WS_RE.sub(" ", raw_q.strip().splitlines()[0]).strip()[:300]
    return ""


def _clean_text(raw: Any, limit: int = 380) -> str:
    if not raw:
        return ""
    text = html.unescape(_HTML_TAG_RE.sub(" ", str(raw)))
    text = re.sub(r"\s+([.,;:!?])", r"\1", _WS_RE.sub(" ", text)).strip()
    if len(text) > limit:
        text = text[: max(0, limit - 1)].rstrip() + "…"
    return text


def _canonical_dedup_key(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    doi_m = _DOI_PATH_RE.match(raw)
    if doi_m:
        return f"doi:{doi_m.group(1).rstrip('.,;)/').lower()}"
    arxiv_m = _ARXIV_ID_RE.search(raw)
    if arxiv_m:
        return f"arxiv:{arxiv_m.group(1).lower()}"
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/") or "/"
    kept_q = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid", "ref")
    ]
    query = urllib.parse.urlencode(sorted(kept_q))
    return f"{host}{path}" + (f"?{query}" if query else "")


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    return ctx


def _http_fetch(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = PER_BACKEND_TIMEOUT,
    proxy: str | None = None,
) -> tuple[int, bytes]:
    req_headers = {"User-Agent": _USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    handlers: list[Any] = [urllib.request.HTTPSHandler(context=_ssl_context())]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=max(1.0, float(timeout))) as resp:
            return int(getattr(resp, "status", 200)), resp.read(2_000_000)
    except urllib.error.HTTPError as err:
        body = b""
        with contextlib.suppress(Exception):
            body = err.read(200_000)
        return int(err.code), body


def _reconstruct_openalex_abstract(inverted: Any, limit: int = 340) -> str:
    if not isinstance(inverted, Mapping) or not inverted:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos < 120:
                pairs.append((pos, word))
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    return _clean_text(" ".join(word for _, word in pairs), limit=limit)


def _short_keywords(query: str, max_words: int = 4) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9_+-]+", query) if len(w) >= 2]
    core = [w for w in words if w.lower() not in _STOPWORDS]
    chosen = (core or words)[:max_words]
    return " ".join(chosen) if chosen else query[:120]


def _search_openalex(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    q_params: dict[str, str] = {
        "search": query,
        "per-page": "6",
        "mailto": "ecogym@example.org",
        "select": "id,doi,title,publication_year,cited_by_count,primary_location,abstract_inverted_index",
    }
    oa_key = (os.environ.get("OPENALEX_API_KEY") or "").strip()
    if oa_key:
        q_params["api_key"] = oa_key
    params = urllib.parse.urlencode(q_params)
    payload = _fetch_json("openalex", f"https://api.openalex.org/works?{params}", timeout=timeout, proxy=proxy)
    out: list[SearchResult] = []
    for item in payload.get("results") or ():
        if not isinstance(item, Mapping):
            continue
        title = _clean_text(item.get("title"), limit=220)
        if not title:
            continue
        loc = item.get("primary_location") if isinstance(item.get("primary_location"), Mapping) else {}
        url = str(loc.get("landing_page_url") or item.get("doi") or item.get("id") or "").strip()
        if url.startswith("10."):
            url = f"https://doi.org/{url}"
        if not url.startswith(("http://", "https://")):
            continue
        year = item.get("publication_year")
        cited = item.get("cited_by_count")
        year_str = str(year) if isinstance(year, int) and year > 1800 else ""
        meta_parts = ["OpenAlex"]
        if year_str:
            meta_parts.append(year_str)
        if isinstance(cited, int) and cited > 0:
            meta_parts.append(f"cited:{cited}")
        src_obj = loc.get("source") if isinstance(loc.get("source"), Mapping) else {}
        venue = _clean_text(src_obj.get("display_name"), limit=60)
        if venue:
            meta_parts.append(venue)
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        prefix = f"[{' · '.join(meta_parts)}]"
        snippet = f"{prefix} {abstract}".strip() if abstract else prefix
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=year_str, backend="openalex"))
    return out


def _search_arxiv(
    query: str,
    *,
    timeout: float,
    proxy: str | None = None,
    cancel: threading.Event | None = None,
) -> list[SearchResult]:
    global _ARXIV_LAST_CALL
    # Respect arXiv's polite 3-second spacing between requests to avoid self-triggered 429s.
    with _ARXIV_PACE_LOCK:
        now_m = time.monotonic()
        wait_s = ARXIV_MIN_INTERVAL_SECONDS - (now_m - _ARXIV_LAST_CALL)
        if wait_s > 0.0 and wait_s < timeout * 0.5:
            if cancel is not None:
                if cancel.wait(wait_s):
                    raise RuntimeError("cancelled")
            else:
                time.sleep(wait_s)
        _ARXIV_LAST_CALL = time.monotonic()
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9_+-]+", query) if len(tok) >= 2][:10]
    q_expr = " AND ".join(f"all:{tok}" for tok in tokens) if tokens else f"all:{query}"
    params = urllib.parse.urlencode(
        {
            "search_query": q_expr,
            "start": "0",
            "max_results": "5",
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    status, raw = _http_fetch(
        f"https://export.arxiv.org/api/query?{params}",
        headers={"Accept": "application/atom+xml"},
        timeout=timeout,
        proxy=proxy,
    )
    if status != 200:
        raise RuntimeError(f"arxiv HTTP {status}")
    root = ET.fromstring(raw.decode("utf-8", "replace"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out: list[SearchResult] = []
    for entry in root.findall("a:entry", ns):
        title = _clean_text(entry.findtext("a:title", "", ns), limit=220)
        url = (entry.findtext("a:id", "", ns) or "").strip()
        if url.startswith("http://arxiv.org/"):
            url = "https://" + url[len("http://") :]
        if not title or not url.startswith(("http://", "https://")):
            continue
        published = (entry.findtext("a:published", "", ns) or "").strip()[:10]
        summary = _clean_text(entry.findtext("a:summary", "", ns), limit=340)
        tag = f"[arXiv · {published}]" if published else "[arXiv]"
        snippet = f"{tag} {summary}".strip() if summary else tag
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=published, backend="arxiv"))
    return out


def _search_crossref(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "rows": "6",
            "filter": "type:journal-article,type:proceedings-article",
            "mailto": "ecogym@example.org",
            "select": (
                "DOI,title,published-print,published-online,issued,"
                "is-referenced-by-count,container-title,abstract,URL"
            ),
        }
    )
    payload = _fetch_json("crossref", f"https://api.crossref.org/works?{params}", timeout=timeout, proxy=proxy)
    items = (payload.get("message") or {}).get("items") or ()
    out: list[SearchResult] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        titles = item.get("title")
        raw_title = titles[0] if isinstance(titles, list) and titles else titles
        title = _clean_text(raw_title, limit=220)
        if not title:
            continue
        doi = str(item.get("DOI") or "").strip()
        url = f"https://doi.org/{doi}" if doi else str(item.get("URL") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        year_str = ""
        for date_field in ("issued", "published-print", "published-online"):
            dp = (item.get(date_field) or {}).get("date-parts") if isinstance(item.get(date_field), Mapping) else None
            if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
                yr = dp[0][0]
                if isinstance(yr, int) and yr > 1800:
                    year_str = str(yr)
                    break
        cited = item.get("is-referenced-by-count")
        meta = ["CrossRef"]
        if year_str:
            meta.append(year_str)
        if isinstance(cited, int) and cited > 0:
            meta.append(f"cited:{cited}")
        ct = item.get("container-title")
        venue = _clean_text(ct[0] if isinstance(ct, list) and ct else ct, limit=60)
        if venue:
            meta.append(venue)
        abstract = _clean_text(item.get("abstract"), limit=340)
        tag = f"[{' · '.join(meta)}]"
        snippet = f"{tag} {abstract}".strip() if abstract else tag
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=year_str, backend="crossref"))
    return out


def _search_pubmed(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    short_q = _short_keywords(query, max_words=5)
    half_t = max(2.0, timeout * 0.55)
    es_dict: dict[str, str] = {"db": "pubmed", "term": short_q, "retmode": "json", "retmax": "5"}
    ncbi_key = (os.environ.get("NCBI_API_KEY") or "").strip()
    if ncbi_key:
        es_dict["api_key"] = ncbi_key
    es_params = urllib.parse.urlencode(es_dict)
    status, raw = _http_fetch(
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{es_params}",
        timeout=half_t,
        proxy=proxy,
    )
    if status != 200:
        raise RuntimeError(f"pubmed esearch HTTP {status}")
    idlist = ((json.loads(raw.decode("utf-8", "replace")).get("esearchresult") or {}).get("idlist")) or []
    if not idlist:
        return []
    sum_dict: dict[str, str] = {"db": "pubmed", "id": ",".join(idlist[:5]), "retmode": "json"}
    if ncbi_key:
        sum_dict["api_key"] = ncbi_key
    sum_params = urllib.parse.urlencode(sum_dict)
    status2, raw2 = _http_fetch(
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{sum_params}",
        timeout=half_t,
        proxy=proxy,
    )
    if status2 != 200:
        raise RuntimeError(f"pubmed esummary HTTP {status2}")
    result_map = json.loads(raw2.decode("utf-8", "replace")).get("result") or {}
    out: list[SearchResult] = []
    for pmid in idlist[:5]:
        item = result_map.get(str(pmid))
        if not isinstance(item, Mapping):
            continue
        title = _clean_text(item.get("title"), limit=220)
        if not title:
            continue
        doi = ""
        for aid in item.get("articleids") or ():
            if isinstance(aid, Mapping) and aid.get("idtype") == "doi" and aid.get("value"):
                doi = str(aid["value"]).strip()
                break
        url = f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        pubdate = str(item.get("pubdate") or "").strip()
        year_m = re.search(r"\b(19|20)\d{2}\b", pubdate)
        year_str = year_m.group(0) if year_m else ""
        journal = _clean_text(item.get("fulljournalname") or item.get("source"), limit=60)
        meta = ["PubMed"]
        if year_str:
            meta.append(year_str)
        if journal:
            meta.append(journal)
        authors = [
            a.get("name", "")
            for a in (item.get("authors") or [])[:3]
            if isinstance(a, Mapping) and a.get("name")
        ]
        author_part = f"Authors: {', '.join(authors)}" if authors else ""
        tag = f"[{' · '.join(meta)}]"
        snippet = f"{tag} {author_part}".strip() if author_part else tag
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=year_str, backend="pubmed"))
    return out


def _search_github(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    short_q = _short_keywords(query, max_words=3)
    params = urllib.parse.urlencode({"q": short_q, "sort": "stars", "order": "desc", "per_page": "4"})
    headers = {"Accept": "application/vnd.github+json"}
    gh_tok = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"
    payload = _fetch_json(
        "github",
        f"https://api.github.com/search/repositories?{params}",
        headers=headers,
        timeout=min(timeout, 7.0),
        proxy=proxy,
    )
    out: list[SearchResult] = []
    for item in payload.get("items") or ():
        if not isinstance(item, Mapping):
            continue
        url = str(item.get("html_url") or "").strip()
        full_name = _clean_text(item.get("full_name"), limit=120)
        if not url.startswith(("http://", "https://")) or not full_name:
            continue
        stars = item.get("stargazers_count")
        lang = _clean_text(item.get("language"), limit=30)
        updated = str(item.get("updated_at") or "")[:10]
        desc = _clean_text(item.get("description"), limit=300)
        meta = ["GitHub"]
        if isinstance(stars, int) and stars > 0:
            meta.append(f"★{stars}")
        if lang:
            meta.append(lang)
        tag = f"[{' · '.join(meta)}]"
        snippet = f"{tag} {desc}".strip() if desc else tag
        out.append(SearchResult(url=url, title=full_name, snippet=snippet, page_age=updated, backend="github"))
    return out


def _infer_hf_pipeline_tag(query: str) -> str:
    if _HF_TS_QUERY_RE.search(query):
        return "time-series-forecasting"
    if _HF_TABULAR_QUERY_RE.search(query):
        return "tabular-regression"
    return ""


def _is_valid_hf_owner(owner: str) -> bool:
    return bool(owner) and any(ch.isalpha() for ch in owner)


def _is_plausible_bare_repo_pair(owner: str, repo: str) -> bool:
    """Reject slash-separated prose/acronyms (e.g. ``state-space/ODE``) as bare repo IDs."""

    o_low = owner.lower()
    r_low = repo.lower()
    if (
        not _is_valid_hf_owner(owner)
        or not repo
        or repo.isdigit()
        or o_low in _STOPWORDS
        or r_low in _STOPWORDS
        or o_low in _MODEL_HUB_GENERIC_TOKENS
        or r_low in _MODEL_HUB_GENERIC_TOKENS
    ):
        return False
    return not (repo.isupper() and len(repo) <= 4)


def _extract_query_refs(query: str) -> dict[str, Any]:
    """Extract URL-grounded HF/code/PyPI references and return a URL-stripped residual query."""

    hf_repos: list[str] = []
    code_repos: list[tuple[str, str]] = []
    pypi_pkgs: list[str] = []
    seen_hf: set[str] = set()
    seen_code: set[tuple[str, str]] = set()
    seen_pypi: set[str] = set()
    remove_spans: list[tuple[int, int]] = []

    for match in _URL_OR_HOST_PATH_RE.finditer(query):
        full = match.group(0)
        host = match.group(1).lower()
        if host.startswith("www."):
            host = host[4:]
        raw_path = match.group(2) or ""
        has_scheme = full.lower().startswith(("http://", "https://"))
        tld = host.rsplit(".", 1)[-1]
        is_url = has_scheme or (bool(raw_path) and tld in _NON_MODEL_TLDS and any(ch.isalpha() for ch in host))
        if not is_url:
            continue
        remove_spans.append(match.span())
        path_only = raw_path.split("?", 1)[0].split("#", 1)[0].rstrip(".,;:!?)']\"`")
        segments = [seg for seg in path_only.split("/") if seg]
        if host in _HF_HOSTS and len(segments) >= 2:
            owner, repo = segments[0], segments[1]
            candidate = f"{owner}/{repo}"
            if (
                owner.lower() not in _HF_NON_REPO_PREFIXES
                and _is_valid_hf_owner(owner)
                and _HF_REPO_RE.fullmatch(candidate)
                and candidate.lower() not in seen_hf
            ):
                seen_hf.add(candidate.lower())
                hf_repos.append(candidate)
        elif host in _CODE_HOSTS and len(segments) >= 2:
            owner = segments[0]
            repo = segments[1].removesuffix(".git").strip("._-")
            key = (owner.lower(), repo.lower())
            if (
                owner.lower() not in _CODE_HOST_NON_REPO_PREFIXES
                and len(repo) >= 2
                and key not in seen_code
            ):
                seen_code.add(key)
                code_repos.append((owner, repo))
        elif host in _PYPI_HOSTS and len(segments) >= 2 and segments[0].lower() in ("project", "pypi"):
            pkg = segments[1].strip("._-")
            if len(pkg) >= 2 and pkg.lower() not in seen_pypi:
                seen_pypi.add(pkg.lower())
                pypi_pkgs.append(pkg)

    chars = list(query)
    for start, end in remove_spans:
        for idx in range(start, end):
            chars[idx] = " "
    without_urls = "".join(chars)

    explicit_spans: list[tuple[int, int]] = []
    for match in _HF_EXPLICIT_REPO_RE.finditer(without_urls):
        candidate = match.group(1)
        owner = candidate.split("/", 1)[0]
        if not _is_valid_hf_owner(owner):
            continue
        if candidate.lower() not in seen_hf:
            seen_hf.add(candidate.lower())
            hf_repos.append(candidate)
        explicit_spans.append(match.span())

    if explicit_spans:
        chars2 = list(without_urls)
        for start, end in explicit_spans:
            for idx in range(start, end):
                chars2[idx] = " "
        without_urls = "".join(chars2)

    clean_query = _WS_RE.sub(" ", without_urls).strip()
    return {
        "hf_repos": hf_repos,
        "code_repos": code_repos,
        "pypi_pkgs": pypi_pkgs,
        "clean_query": clean_query,
    }


def _extract_bare_hf_repo(clean_query: str) -> str | None:
    """Extract a plausible bare ``owner/repo`` token from an already intent-gated query."""

    for match in _HF_REPO_RE.finditer(clean_query):
        cand = match.group(1)
        owner, repo = cand.split("/", 1)
        if _is_plausible_bare_repo_pair(owner, repo):
            return cand
    return None


def _search_huggingface(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    """Query HuggingFace Hub's public zero-key models API for exact ``owner/repo`` IDs & metadata."""

    refs = _extract_query_refs(query)
    explicit_hf_repos: list[str] = refs["hf_repos"]
    code_repos: list[tuple[str, str]] = refs["code_repos"]
    clean_query: str = refs["clean_query"]
    has_hf_intent = bool(_HF_INTENT_RE.search(clean_query))
    if not (explicit_hf_repos or has_hf_intent):
        return []

    has_hf_hub_mention = bool(_HF_HUB_MENTION_RE.search(clean_query))
    bare_repo = _extract_bare_hf_repo(clean_query) if (has_hf_hub_mention and not explicit_hf_repos) else None
    exact_repo = explicit_hf_repos[0] if explicit_hf_repos else bare_repo
    exact_repo_low = exact_repo.lower() if exact_repo else ""

    headers: dict[str, str] = {"Accept": "application/json"}
    hf_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"

    inferred_tag = _infer_hf_pipeline_tag(clean_query)
    attempts: list[tuple[str, str]] = []
    if exact_repo:
        attempts.append((exact_repo, ""))
    raw_words = [
        w.strip("._-")
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,40}", clean_query)
        if w.strip("._-") and not w.strip("._-").isdigit()
    ]
    specific: list[str] = []
    seen_spec: set[str] = set()
    for _owner, repo_name in code_repos:
        low = repo_name.lower()
        if (
            len(repo_name) >= 3
            and low not in seen_spec
            and low not in _STOPWORDS
            and low not in _MODEL_HUB_GENERIC_TOKENS
        ):
            seen_spec.add(low)
            specific.append(repo_name)
    for w in raw_words:
        low = w.lower()
        if len(w) >= 3 and low not in seen_spec and low not in _STOPWORDS and low not in _MODEL_HUB_GENERIC_TOKENS:
            seen_spec.add(low)
            specific.append(w)
    if specific:
        pair_q = " ".join(specific[:2])
        if (pair_q, inferred_tag) not in attempts:
            attempts.append((pair_q, inferred_tag))
        if len(specific) >= 2 and (specific[0], inferred_tag) not in attempts:
            attempts.append((specific[0], inferred_tag))
        elif inferred_tag and (specific[0], "") not in attempts:
            attempts.append((specific[0], ""))
    elif explicit_hf_repos:
        repo_part = explicit_hf_repos[0].split("/", 1)[1]
        if repo_part and (repo_part, inferred_tag) not in attempts:
            attempts.append((repo_part, inferred_tag))
    elif inferred_tag:
        attempts.append(("", inferred_tag))
    else:
        fallback_q = _short_keywords(clean_query, max_words=3)
        if fallback_q and (fallback_q, "") not in attempts:
            attempts.append((fallback_q, ""))

    def _filter_hf_items(raw_items: list[Any]) -> list[Mapping[str, Any]]:
        kept: list[Mapping[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, Mapping) or item.get("private"):
                continue
            model_id = str(item.get("id") or item.get("modelId") or "").strip()
            if "/" not in model_id:
                continue
            ptag = _clean_text(item.get("pipeline_tag"), limit=40)
            if inferred_tag and ptag in _HF_MISMATCHED_MODALITIES:
                continue
            dl = item.get("downloads")
            lk = item.get("likes")
            has_signal = (isinstance(dl, int) and dl > 0) or (isinstance(lk, int) and lk > 0)
            if not has_signal and (not exact_repo_low or model_id.lower() != exact_repo_low):
                continue
            kept.append(item)
        return kept

    items: list[Mapping[str, Any]] = []
    per_call_timeout = min(timeout, 6.0)
    for term, ptag_filter in attempts[:2]:
        query_params: dict[str, str] = {"sort": "downloads", "direction": "-1", "limit": "5"}
        if term:
            query_params["search"] = term
        if ptag_filter:
            query_params["pipeline_tag"] = ptag_filter
        params = urllib.parse.urlencode(query_params)
        payload = _fetch_json(
            "huggingface",
            f"https://huggingface.co/api/models?{params}",
            headers=headers,
            timeout=per_call_timeout,
            proxy=proxy,
        )
        if isinstance(payload, list) and payload:
            filtered = _filter_hf_items(payload)
            if filtered:
                items = filtered
                break

    out: list[SearchResult] = []
    for item in items:
        model_id = str(item.get("id") or item.get("modelId") or "").strip()
        downloads = item.get("downloads")
        likes = item.get("likes")
        pipeline_tag = _clean_text(item.get("pipeline_tag"), limit=40)
        library_name = _clean_text(item.get("library_name"), limit=40)
        tags = [str(t) for t in (item.get("tags") or ()) if isinstance(t, str)]
        license_tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "")
        gated = bool(item.get("gated"))
        last_mod = str(item.get("lastModified") or item.get("createdAt") or "")[:10]

        meta = ["HuggingFace"]
        if isinstance(downloads, int) and downloads > 0:
            meta.append(f"dl:{downloads}")
        if isinstance(likes, int) and likes > 0:
            meta.append(f"♥{likes}")
        if pipeline_tag:
            meta.append(pipeline_tag)
        if library_name:
            meta.append(f"lib:{library_name}")
        if license_tag:
            meta.append(f"license:{license_tag[:30]}")
        if gated:
            meta.append("gated")

        tag_line = f"[{' · '.join(meta)}]"
        extra_tags = ", ".join(t for t in tags if not t.startswith(("region:", "arxiv:", "license:")))[:180]
        body = f"hf_repo_id={model_id}" + (f" · tags: {extra_tags}" if extra_tags else "")
        out.append(
            SearchResult(
                url=f"https://huggingface.co/{model_id}",
                title=f"{model_id} (HuggingFace)",
                snippet=f"{tag_line} {body}",
                page_age=last_mod,
                backend="huggingface",
            )
        )
    return out


def _pypi_metadata_relevant(info: Mapping[str, Any], pkg: str, query: str) -> bool:
    """Reject coincidental PyPI name collisions whose metadata shares zero context with ``query``."""

    pkg_low = pkg.lower()
    pkg_parts = {p for p in re.split(r"[-_.]+", pkg_low) if p}
    context_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z]{4,30}", query)
        if w.lower() not in _STOPWORDS
        and w.lower() not in _PYPI_WRAPPER_TOKENS
        and w.lower() != pkg_low
        and w.lower() not in pkg_parts
    ]
    if not context_words:
        return True
    classifiers = info.get("classifiers")
    cls_text = " ".join(str(c) for c in classifiers) if isinstance(classifiers, list) else ""
    keywords = info.get("keywords")
    kw_text = " ".join(str(k) for k in keywords) if isinstance(keywords, list) else str(keywords or "")
    haystack = " ".join(
        [
            str(info.get("summary") or ""),
            kw_text,
            cls_text,
            str(info.get("description") or "")[:1200],
        ]
    ).lower()
    if not haystack.strip():
        return False
    if _PYPI_ML_QUERY_RE.search(query) and _PYPI_ML_METADATA_RE.search(haystack):
        return True
    for w in dict.fromkeys(context_words):
        stem = w[:5] if len(w) >= 6 else w
        if re.search(rf"\b{re.escape(stem)}", haystack):
            return True
    return False


def _search_pypi(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    """Resolve exact PyPI package metadata for candidate package tokens in software/model queries."""

    refs = _extract_query_refs(query)
    clean_query: str = refs["clean_query"]
    explicit_matches = [m.group(1).strip("._-") for m in _PYPI_EXPLICIT_PKG_RE.finditer(clean_query)]
    explicit_matches.extend(refs["pypi_pkgs"])
    has_pypi_intent = bool(_PYPI_INTENT_RE.search(clean_query))
    if not (explicit_matches or refs["code_repos"] or has_pypi_intent):
        return []
    candidates: list[str] = []
    seen_low: set[str] = set()
    explicit_low: set[str] = set()
    for pkg_exp in explicit_matches:
        low = pkg_exp.lower()
        if len(pkg_exp) >= 2 and low not in seen_low and low not in _STOPWORDS:
            seen_low.add(low)
            explicit_low.add(low)
            candidates.append(pkg_exp)
    for _owner, repo_part in refs["code_repos"]:
        low = repo_part.lower()
        if (
            len(repo_part) >= 2
            and low not in seen_low
            and low not in _STOPWORDS
            and low not in _MODEL_HUB_GENERIC_TOKENS
        ):
            seen_low.add(low)
            explicit_low.add(low)
            candidates.append(repo_part)
    for hf_repo in refs["hf_repos"]:
        repo_part = hf_repo.split("/", 1)[1].strip("._-")
        low = repo_part.lower()
        if (
            len(repo_part) >= 3
            and low not in seen_low
            and low not in _STOPWORDS
            and low not in _MODEL_HUB_GENERIC_TOKENS
        ):
            seen_low.add(low)
            candidates.append(repo_part)
    if _HF_HUB_MENTION_RE.search(clean_query):
        for match in _HF_REPO_RE.finditer(clean_query):
            owner_part, raw_repo = match.group(1).split("/", 1)
            repo_part = raw_repo.strip("._-")
            low = repo_part.lower()
            if (
                len(repo_part) >= 3
                and _is_plausible_bare_repo_pair(owner_part, repo_part)
                and low not in seen_low
            ):
                seen_low.add(low)
                candidates.append(repo_part)
    if has_pypi_intent:
        for match in _PYPI_TOKEN_RE.finditer(clean_query):
            tok = match.group(1).strip("._-")
            low = tok.lower()
            if (
                len(tok) < 3
                or tok.isdigit()
                or "." in tok
                or low in seen_low
                or low in _STOPWORDS
                or low in _MODEL_HUB_GENERIC_TOKENS
            ):
                continue
            seen_low.add(low)
            candidates.append(tok)
    if not candidates:
        return []

    out: list[SearchResult] = []
    per_pkg_timeout = min(timeout, 4.0)
    for pkg in candidates[:3]:
        status, raw = _http_fetch(
            f"https://pypi.org/pypi/{urllib.parse.quote(pkg, safe='')}/json",
            headers={"Accept": "application/json"},
            timeout=per_pkg_timeout,
            proxy=proxy,
        )
        if status == 429:
            raise RuntimeError("pypi HTTP 429")
        if status != 200:
            continue
        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            continue
        info = payload.get("info") if isinstance(payload, Mapping) else None
        if not isinstance(info, Mapping):
            continue
        name = _clean_text(info.get("name"), limit=80)
        version = _clean_text(info.get("version"), limit=40)
        if not name:
            continue
        if pkg.lower() not in explicit_low and not _pypi_metadata_relevant(info, pkg, clean_query):
            continue
        summary = _clean_text(info.get("summary"), limit=260)
        lic = _clean_text(info.get("license") or info.get("license_expression"), limit=40)
        req_py = _clean_text(info.get("requires_python"), limit=30)
        meta = ["PyPI", f"{name}=={version}" if version else name]
        if lic and lic.upper() != "UNKNOWN":
            meta.append(lic)
        if req_py:
            meta.append(f"py{req_py}")
        page_age = ""
        urls = payload.get("urls") if isinstance(payload, Mapping) else None
        if isinstance(urls, list) and urls and isinstance(urls[0], Mapping):
            page_age = str(urls[0].get("upload_time_iso_8601") or urls[0].get("upload_time") or "")[:10]
        snippet = f"[{' · '.join(meta)}] pypi_package={name}" + (f" · {summary}" if summary else "")
        out.append(
            SearchResult(
                url=f"https://pypi.org/project/{urllib.parse.quote(name, safe='')}/",
                title=f"{name} {version} (PyPI)".strip(),
                snippet=snippet,
                page_age=page_age,
                backend="pypi",
            )
        )
    return out


def _search_europepmc(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "format": "json",
            "pageSize": "5",
            "resultType": "lite",
        }
    )
    payload = _fetch_json(
        "europepmc",
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}",
        timeout=timeout,
        proxy=proxy,
    )
    results = (payload.get("resultList") or {}).get("result") or ()
    out: list[SearchResult] = []
    for item in results:
        if not isinstance(item, Mapping):
            continue
        title = _clean_text(item.get("title"), limit=220)
        if not title:
            continue
        doi = str(item.get("doi") or "").strip()
        src = str(item.get("source") or "").strip()
        eid = str(item.get("id") or "").strip()
        if doi:
            url = f"https://doi.org/{doi}"
        elif src and eid:
            url = f"https://europepmc.org/article/{urllib.parse.quote(src)}/{urllib.parse.quote(eid)}"
        else:
            continue
        year_str = str(item.get("pubYear") or "").strip()[:4]
        cited = item.get("citedByCount")
        meta = ["EuropePMC"]
        if year_str.isdigit():
            meta.append(year_str)
        if isinstance(cited, int) and cited > 0:
            meta.append(f"cited:{cited}")
        journal = _clean_text((item.get("journalInfo") or {}).get("journal", {}).get("title"), limit=55)
        if journal:
            meta.append(journal)
        abstract = _clean_text(item.get("abstractText"), limit=340)
        tag = f"[{' · '.join(meta)}]"
        snippet = f"{tag} {abstract}".strip() if abstract else tag
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=year_str, backend="europepmc"))
    return out


def _search_wikipedia(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    def _run_wiki(q_str: str) -> list[Any]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": q_str,
                "srlimit": "4",
                "format": "json",
                "utf8": "1",
            }
        )
        status, raw = _http_fetch(
            f"https://en.wikipedia.org/w/api.php?{params}",
            timeout=timeout,
            proxy=proxy,
        )
        if status != 200:
            raise RuntimeError(f"wikipedia HTTP {status}")
        payload = json.loads(raw.decode("utf-8", "replace"))
        return list((payload.get("query") or {}).get("search") or ())

    items = _run_wiki(query)
    if not items:
        short_q = _short_keywords(query, max_words=3)
        if short_q and short_q.casefold() != query.casefold():
            items = _run_wiki(short_q)
    out: list[SearchResult] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        title = _clean_text(item.get("title"), limit=200)
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="()_-.")
        url = f"https://en.wikipedia.org/wiki/{slug}"
        ts = str(item.get("timestamp") or "")[:10]
        snip = _clean_text(item.get("snippet"), limit=320)
        snippet = f"[Wikipedia] {snip}".strip() if snip else "[Wikipedia]"
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=ts, backend="wikipedia"))
    return out


def _unwrap_ddg_href(href: str) -> str:
    raw = html.unescape(href).strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urllib.parse.urlsplit(raw)
    if "duckduckgo.com" in parsed.netloc.lower() and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get("uddg") or [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return raw


def _search_duckduckgo(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    status, raw = _http_fetch(
        "https://html.duckduckgo.com/html/",
        method="POST",
        headers={
            "User-Agent": _DDG_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data=data,
        timeout=min(timeout, DDG_TIMEOUT),
        proxy=proxy,
    )
    if status != 200:
        # 202/403/429 indicates anti-bot challenge or rate limit; cool down cleanly without bypassing.
        if status in (202, 403, 429):
            mark_backend_rate_limited("duckduckgo")
            return []
        raise RuntimeError(f"duckduckgo HTTP {status}")
    text = raw.decode("utf-8", "replace")
    links = _DDG_LINK_RE.findall(text)
    if not links:
        return []
    snippets = [_clean_text(s, limit=320) for s in _DDG_SNIPPET_RE.findall(text)]
    out: list[SearchResult] = []
    for idx, (href, raw_title) in enumerate(links[:5]):
        url = _unwrap_ddg_href(href)
        title = _clean_text(raw_title, limit=200)
        if not title or not url.startswith(("http://", "https://")):
            continue
        snip = snippets[idx] if idx < len(snippets) else ""
        snippet = f"[Web] {snip}".strip() if snip else "[Web]"
        out.append(SearchResult(url=url, title=title, snippet=snippet, backend="duckduckgo"))
    return out


def _collect_web_results(
    items: Sequence[Any],
    *,
    backend: str,
    tag: str,
    url_key: str,
    snippet_key: str,
    age_keys: Sequence[str],
    age_limit: int = 20,
) -> list[SearchResult]:
    out: list[SearchResult] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        url = str(item.get(url_key) or "").strip()
        title = _clean_text(item.get("title"), limit=220)
        if not title or not url.startswith(("http://", "https://")):
            continue
        snip = _clean_text(item.get(snippet_key), limit=360)
        age = ""
        for ak in age_keys:
            if item.get(ak):
                age = str(item.get(ak))[:age_limit]
                break
        snippet = f"[{tag}] {snip}".strip() if snip else f"[{tag}]"
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=age, backend=backend))
    return out


def _fetch_json(
    label: str,
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = PER_BACKEND_TIMEOUT,
    proxy: str | None = None,
) -> Any:
    status, raw = _http_fetch(url, method=method, headers=headers, data=data, timeout=timeout, proxy=proxy)
    if status != 200:
        raise RuntimeError(f"{label} HTTP {status}")
    return json.loads(raw.decode("utf-8", "replace"))


def _search_tavily(query: str, api_key: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    body = json.dumps(
        {"api_key": api_key, "query": query, "max_results": 6, "search_depth": "basic", "include_answer": False}
    ).encode("utf-8")
    payload = _fetch_json(
        "tavily",
        "https://api.tavily.com/search",
        method="POST",
        headers={"Content-Type": "application/json"},
        data=body,
        timeout=timeout,
        proxy=proxy,
    )
    return _collect_web_results(
        payload.get("results") or (),
        backend="tavily",
        tag="Tavily",
        url_key="url",
        snippet_key="content",
        age_keys=("published_date",),
        age_limit=10,
    )


def _search_brave(query: str, api_key: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    params = urllib.parse.urlencode({"q": query, "count": "6"})
    payload = _fetch_json(
        "brave",
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        timeout=timeout,
        proxy=proxy,
    )
    return _collect_web_results(
        (payload.get("web") or {}).get("results") or (),
        backend="brave",
        tag="Brave",
        url_key="url",
        snippet_key="description",
        age_keys=("age", "page_age"),
    )


def _search_serper(query: str, api_key: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    body = json.dumps({"q": query, "num": 6}).encode("utf-8")
    payload = _fetch_json(
        "serper",
        "https://google.serper.dev/search",
        method="POST",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        data=body,
        timeout=timeout,
        proxy=proxy,
    )
    return _collect_web_results(
        payload.get("organic") or (),
        backend="serper",
        tag="Serper",
        url_key="link",
        snippet_key="snippet",
        age_keys=("date",),
    )


def extract_results_from_anthropic_body(body: Mapping[str, Any], *, backend: str = "deepseek") -> list[SearchResult]:
    """Parse ``web_search_result`` items (and citation snippet fallbacks) from an Anthropic response."""

    blocks = body.get("content")
    if not isinstance(blocks, list):
        return []
    citation_map: dict[str, str] = {}
    for block in blocks:
        if not isinstance(block, Mapping) or block.get("type") != "text":
            continue
        for cite in block.get("citations") or ():
            if not isinstance(cite, Mapping):
                continue
            c_url = str(cite.get("url") or "").strip()
            c_text = str(cite.get("cited_text") or "").strip()
            if c_url and c_text and c_url not in citation_map:
                citation_map[c_url] = c_text

    out: list[SearchResult] = []
    for block in blocks:
        if not isinstance(block, Mapping) or block.get("type") != "web_search_tool_result":
            continue
        for item in block.get("content") or ():
            if not isinstance(item, Mapping) or item.get("type") != "web_search_result":
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            title = _clean_text(item.get("title") or url, limit=220)
            raw_snip = item.get("snippet") or citation_map.get(url) or ""
            snip = _clean_text(raw_snip, limit=360)
            age = str(item.get("page_age") or "").strip()[:30]
            out.append(SearchResult(url=url, title=title, snippet=snip, page_age=age, backend=backend))
    return out


def _call_deepseek_upstream(
    *,
    upstream_url: str,
    api_key: str,
    subpath: str,
    request_bytes: bytes,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 20.0,
    proxy: str | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    """Invoke DeepSeek's upstream Anthropic search endpoint directly from the host."""

    parsed = urllib.parse.urlsplit(upstream_url)
    base_path = parsed.path.rstrip("/")
    rel = subpath if subpath.startswith("/") else "/" + subpath
    full_path = base_path + rel
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "Authorization": f"Bearer {api_key}",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    if extra_headers:
        for k, v in extra_headers.items():
            kl = k.lower()
            if kl in ("anthropic-version", "anthropic-beta", "user-agent"):
                headers[k] = v

    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn: http.client.HTTPConnection
    if parsed.scheme == "http":
        conn = http.client.HTTPConnection(host, port, timeout=max(2.0, float(timeout)))
    else:
        ctx = _ssl_context()
        if proxy:
            pr = urllib.parse.urlsplit(proxy)
            conn = http.client.HTTPSConnection(
                pr.hostname or "", pr.port or 80, timeout=max(2.0, float(timeout)), context=ctx
            )
            conn.set_tunnel(host, port)
        else:
            conn = http.client.HTTPSConnection(host, port, timeout=max(2.0, float(timeout)), context=ctx)
    try:
        conn.request("POST", full_path, body=request_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(2_000_000)
        status = int(resp.status)
    finally:
        with contextlib.suppress(Exception):
            conn.close()

    parsed_body: dict[str, Any] | None = None
    with contextlib.suppress(ValueError, UnicodeDecodeError):
        obj = json.loads(raw.decode("utf-8", "replace"))
        if isinstance(obj, dict):
            parsed_body = obj
    detail = ""
    if status != 200:
        if isinstance(parsed_body, dict):
            err_val = parsed_body.get("error")
            if isinstance(err_val, dict):
                detail = str(err_val.get("message") or err_val)[:200]
            elif err_val:
                detail = str(err_val)[:200]
        if not detail:
            detail = raw.decode("utf-8", "replace")[:200]
    return status, parsed_body, detail


def merge_search_results(
    results_by_backend: Mapping[str, Sequence[SearchResult]],
    *,
    order: Sequence[str],
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list[SearchResult]:
    """Deduplicate by canonical URL/DOI/arXiv ID and round-robin interleave across backends."""

    seen: set[str] = set()
    queues: list[collections.deque[SearchResult]] = []
    for name in order:
        items = results_by_backend.get(name) or ()
        if items:
            queues.append(collections.deque(items))
    for name, items in results_by_backend.items():
        if name not in order and items:
            queues.append(collections.deque(items))

    merged: list[SearchResult] = []
    while queues and len(merged) < max_results:
        next_queues: list[collections.deque[SearchResult]] = []
        for dq in queues:
            while dq and len(merged) < max_results:
                cand = dq.popleft()
                key = _canonical_dedup_key(cand.url)
                if not key or key in seen:
                    continue
                seen.add(key)
                merged.append(cand)
                break
            if dq:
                next_queues.append(dq)
        queues = next_queues
    return merged


def build_anthropic_search_response(
    results: Sequence[SearchResult],
    *,
    query: str,
    model: str = "ecogym-hybrid-search",
    backends_succeeded: Sequence[str] = (),
    usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a DSH-compatible Anthropic Messages response containing ``web_search_tool_result``."""

    tool_id = f"srvtoolu_{uuid.uuid4().hex[:16]}"
    items = []
    for res in results:
        entry: dict[str, Any] = {
            "type": "web_search_result",
            "url": res.url,
            "title": res.title,
        }
        if res.snippet:
            entry["snippet"] = res.snippet
        if res.page_age:
            entry["page_age"] = res.page_age
        items.append(entry)

    backends_label = ", ".join(backends_succeeded) if backends_succeeded else "none"
    summary = (
        f"Hybrid search for {query!r} returned {len(items)} deduplicated sources "
        f"(backends: {backends_label})."
    )
    out_usage = dict(usage) if isinstance(usage, Mapping) else {"input_tokens": 0, "output_tokens": 0}
    return {
        "id": f"ecogym_search_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model or "ecogym-hybrid-search",
        "stop_reason": "end_turn",
        "content": [
            {
                "type": "web_search_tool_result",
                "tool_use_id": tool_id,
                "content": items,
            },
            {
                "type": "text",
                "text": summary,
            },
        ],
        "usage": out_usage,
    }


def _search_semanticscholar(query: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "limit": "5",
            "fields": "title,year,citationCount,url,abstract,externalIds,venue",
        }
    )
    headers: dict[str, str] = {}
    s2_key = (os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or "").strip()
    if s2_key:
        headers["x-api-key"] = s2_key
    payload = _fetch_json(
        "semanticscholar",
        f"https://api.semanticscholar.org/graph/v1/paper/search?{params}",
        headers=headers,
        timeout=timeout,
        proxy=proxy,
    )
    out: list[SearchResult] = []
    for item in payload.get("data") or ():
        if not isinstance(item, Mapping):
            continue
        title = _clean_text(item.get("title"), limit=220)
        if not title:
            continue
        ext = item.get("externalIds") if isinstance(item.get("externalIds"), Mapping) else {}
        doi = str(ext.get("DOI") or "").strip()
        arxiv_id = str(ext.get("ArXiv") or "").strip()
        if doi:
            url = f"https://doi.org/{doi}"
        elif arxiv_id:
            url = f"https://arxiv.org/abs/{arxiv_id}"
        else:
            url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        yr = item.get("year")
        year_str = str(yr) if isinstance(yr, int) and yr > 1800 else ""
        cited = item.get("citationCount")
        venue = _clean_text(item.get("venue"), limit=55)
        meta = ["SemanticScholar"]
        if year_str:
            meta.append(year_str)
        if isinstance(cited, int) and cited > 0:
            meta.append(f"cited:{cited}")
        if venue:
            meta.append(venue)
        abstract = _clean_text(item.get("abstract"), limit=340)
        tag = f"[{' · '.join(meta)}]"
        snippet = f"{tag} {abstract}".strip() if abstract else tag
        out.append(SearchResult(url=url, title=title, snippet=snippet, page_age=year_str, backend="semanticscholar"))
    return out


def _search_searxng(query: str, base_url: str, *, timeout: float, proxy: str | None = None) -> list[SearchResult]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/search"):
        endpoint = f"{endpoint}/search"
    params = urllib.parse.urlencode({"q": query, "format": "json", "language": "en"})
    payload = _fetch_json("searxng", f"{endpoint}?{params}", timeout=timeout, proxy=proxy)
    return _collect_web_results(
        (payload.get("results") or ())[:6],
        backend="searxng",
        tag="SearXNG",
        url_key="url",
        snippet_key="content",
        age_keys=("publishedDate",),
        age_limit=10,
    )


def _optional_api_backends(timeout: float, proxy: str | None) -> list[tuple[str, Callable[[str], list[SearchResult]]]]:
    extra: list[tuple[str, Callable[[str], list[SearchResult]]]] = []
    tavily_key = (os.environ.get("TAVILY_API_KEY") or "").strip()
    if tavily_key:
        extra.append(("tavily", lambda q, k=tavily_key: _search_tavily(q, k, timeout=timeout, proxy=proxy)))
    brave_key = (os.environ.get("BRAVE_API_KEY") or "").strip()
    if brave_key:
        extra.append(("brave", lambda q, k=brave_key: _search_brave(q, k, timeout=timeout, proxy=proxy)))
    serper_key = (os.environ.get("SERPER_API_KEY") or "").strip()
    if serper_key:
        extra.append(("serper", lambda q, k=serper_key: _search_serper(q, k, timeout=timeout, proxy=proxy)))
    searxng_url = (os.environ.get("SEARXNG_URL") or "").strip()
    if searxng_url.startswith(("http://", "https://")):
        extra.append(("searxng", lambda q, u=searxng_url: _search_searxng(q, u, timeout=timeout, proxy=proxy)))
    return extra


def execute_hybrid_search(
    *,
    request_body: Mapping[str, Any],
    request_bytes: bytes,
    subpath: str = "/anthropic/v1/messages",
    mode: str = "hybrid",
    deepseek_upstream: str | None = None,
    deepseek_key: str | None = None,
    deepseek_headers: Mapping[str, str] | None = None,
    proxy: str | None = None,
    timeout: float = PER_BACKEND_TIMEOUT,
    max_results: int = DEFAULT_MAX_RESULTS,
    free_backends: Mapping[str, Callable[[str], list[SearchResult]]] | None = None,
    cancel: threading.Event | None = None,
    soft_wait: float | None = None,
) -> HybridSearchOutcome:
    """Run hybrid multi-source search and return an Anthropic Messages payload.

    In ``hybrid`` mode:
    - When ``deepseek_upstream`` + ``deepseek_key`` are present and not in 401/403 cooldown,
      DeepSeek native search runs **concurrently** with the free academic/web pool and optional
      API backends, and all sources are deduplicated and interleaved together.
    - When DeepSeek is unconfigured, cooled down, or returns 401/403 (or any error), DeepSeek is
      circuit-broken on 401/403 and the free backends immediately answer with HTTP 200.
    """

    eff_mode = resolve_search_mode(mode)
    query = extract_query_from_anthropic_request(request_body)
    req_model = str(request_body.get("model") or "ecogym-hybrid-search")

    if eff_mode == "off":
        return HybridSearchOutcome(
            status=403,
            body={"error": {"message": "ecogym gateway: web search is disabled", "type": "ecogym_gateway"}},
            query=query,
            mode=eff_mode,
            backends_succeeded=[],
            backends_failed={"search": "disabled"},
            backend_counts={},
        )

    use_deepseek = bool(eff_mode in ("hybrid", "deepseek") and deepseek_upstream and deepseek_key)
    ds_cooled = False
    if (
        use_deepseek
        and deepseek_upstream
        and deepseek_key
        and is_deepseek_search_cooled_down(deepseek_upstream, deepseek_key)
    ):
        use_deepseek = False
        ds_cooled = True

    use_free = eff_mode in ("hybrid", "free")

    # Fast LRU cache lookup for non-empty queries
    cache_key = (eff_mode, use_deepseek, query.casefold(), int(max_results))
    if query:
        now_m = time.monotonic()
        with _CACHE_LOCK:
            hit = _SEARCH_CACHE.get(cache_key)
            if hit is not None:
                exp, cached_outcome = hit
                if now_m < exp:
                    _SEARCH_CACHE.move_to_end(cache_key)
                    return HybridSearchOutcome(
                        status=cached_outcome.status,
                        body=cached_outcome.body,
                        query=cached_outcome.query,
                        mode=cached_outcome.mode,
                        backends_succeeded=list(cached_outcome.backends_succeeded),
                        backends_failed=dict(cached_outcome.backends_failed),
                        backend_counts=dict(cached_outcome.backend_counts),
                        deepseek_status=cached_outcome.deepseek_status,
                        deepseek_auth_failed=cached_outcome.deepseek_auth_failed,
                        deepseek_skipped_cooldown=ds_cooled or cached_outcome.deepseek_skipped_cooldown,
                        cached=True,
                        usage=cached_outcome.usage,
                    )
                _SEARCH_CACHE.pop(cache_key, None)

    per_timeout = max(2.0, min(float(timeout), 18.0))
    ds_timeout = max(per_timeout, min(float(timeout), 30.0))

    backends_to_run: dict[str, Callable[[], Any]] = {}
    if use_deepseek and deepseek_upstream and deepseek_key:
        backends_to_run["deepseek"] = lambda: _call_deepseek_upstream(
            upstream_url=deepseek_upstream,
            api_key=deepseek_key,
            subpath=subpath,
            request_bytes=request_bytes,
            extra_headers=deepseek_headers,
            timeout=ds_timeout,
            proxy=proxy,
        )

    if use_free and query:
        if free_backends is not None:
            for bname, fn in free_backends.items():
                if not is_backend_cooled_down(bname):
                    backends_to_run[bname] = lambda f=fn: f(query)
        else:
            candidates: list[tuple[str, Callable[[], list[SearchResult]]]] = [
                *((bname, (lambda f=fn: f(query))) for bname, fn in _optional_api_backends(per_timeout, proxy)),
                ("crossref", lambda: _search_crossref(query, timeout=per_timeout, proxy=proxy)),
                ("openalex", lambda: _search_openalex(query, timeout=per_timeout, proxy=proxy)),
                ("semanticscholar", lambda: _search_semanticscholar(query, timeout=per_timeout, proxy=proxy)),
                ("arxiv", lambda: _search_arxiv(query, timeout=per_timeout, proxy=proxy, cancel=cancel)),
                ("pubmed", lambda: _search_pubmed(query, timeout=per_timeout, proxy=proxy)),
                ("europepmc", lambda: _search_europepmc(query, timeout=per_timeout, proxy=proxy)),
                ("github", lambda: _search_github(query, timeout=per_timeout, proxy=proxy)),
                ("huggingface", lambda: _search_huggingface(query, timeout=per_timeout, proxy=proxy)),
                ("pypi", lambda: _search_pypi(query, timeout=per_timeout, proxy=proxy)),
                ("duckduckgo", lambda: _search_duckduckgo(query, timeout=per_timeout, proxy=proxy)),
                ("wikipedia", lambda: _search_wikipedia(query, timeout=per_timeout, proxy=proxy)),
            ]
            for bname, runner in candidates:
                if not is_backend_cooled_down(bname):
                    backends_to_run[bname] = runner

    results_by_backend: dict[str, list[SearchResult]] = {}
    backends_succeeded: list[str] = []
    backends_failed: dict[str, str] = {}
    ds_status: int | None = None
    ds_auth_failed = False
    ds_raw_body: dict[str, Any] | None = None
    ds_usage: dict[str, Any] | None = None

    if backends_to_run:
        pool = ThreadPoolExecutor(max_workers=min(14, len(backends_to_run)), thread_name_prefix="ecogym-search")
        try:
            futures = {pool.submit(fn): name for name, fn in backends_to_run.items()}
            pending = set(futures.keys())
            started_m = time.monotonic()
            hard_deadline = started_m + ds_timeout + 1.5
            eff_soft_wait = (
                float(soft_wait) if soft_wait is not None else min(SOFT_WAIT_SECONDS, per_timeout * 0.55)
            )
            ds_soft_grace = min(DEEPSEEK_SOFT_GRACE_SECONDS, ds_timeout)
            hit_threshold = min(6, max(1, int(max_results)))
            while pending:
                if cancel is not None and cancel.is_set():
                    for fut in pending:
                        backends_failed[futures[fut]] = "cancelled"
                    break
                now_m = time.monotonic()
                if now_m >= hard_deadline:
                    for fut in pending:
                        backends_failed[futures[fut]] = "timeout"
                    break
                elapsed_m = now_m - started_m
                # Soft-deadline early return: once >=2 backends yielded >=hit_threshold results and soft_wait
                # elapsed (giving DeepSeek its grace window if running), return immediately instead of stalling.
                if eff_mode != "deepseek" and elapsed_m >= eff_soft_wait:
                    non_empty = [b for b, vals in results_by_backend.items() if vals]
                    total_hits = sum(len(vals) for vals in results_by_backend.values())
                    ds_pending = any(futures[f] == "deepseek" for f in pending)
                    if len(non_empty) >= 2 and total_hits >= hit_threshold and (
                        not ds_pending or elapsed_m >= ds_soft_grace
                    ):
                        for fut in pending:
                            backends_failed[futures[fut]] = "soft_timeout_skipped"
                        break
                slice_t = min(0.25, max(0.05, hard_deadline - now_m))
                done, pending = wait(pending, timeout=slice_t, return_when=FIRST_COMPLETED)
                for fut in done:
                    name = futures[fut]
                    try:
                        val = fut.result()
                    except Exception as exc:
                        err_text = f"{type(exc).__name__}: {str(exc)[:180]}"
                        backends_failed[name] = err_text
                        if name != "deepseek" and (
                            "HTTP 429" in err_text or (name == "github" and "HTTP 403" in err_text)
                        ):
                            mark_backend_rate_limited(name)
                        continue
                    if name == "deepseek":
                        status_code, ds_body, detail = val
                        ds_status = status_code
                        ds_raw_body = ds_body
                        if status_code in (401, 403):
                            ds_auth_failed = True
                            if deepseek_upstream and deepseek_key:
                                mark_deepseek_search_auth_broken(deepseek_upstream, deepseek_key)
                            backends_failed["deepseek"] = f"HTTP {status_code}: {detail}"
                        elif status_code != 200 or not isinstance(ds_body, Mapping):
                            backends_failed["deepseek"] = f"HTTP {status_code}: {detail}"
                        else:
                            if isinstance(ds_body.get("usage"), Mapping):
                                ds_usage = dict(ds_body["usage"])
                            ds_items = extract_results_from_anthropic_body(ds_body, backend="deepseek")
                            results_by_backend["deepseek"] = ds_items
                            backends_succeeded.append("deepseek")
                    else:
                        items = list(val or ())
                        if name == "duckduckgo" and not items and is_backend_cooled_down("duckduckgo"):
                            backends_failed["duckduckgo"] = "challenge_or_rate_limited"
                        else:
                            results_by_backend[name] = items
                            backends_succeeded.append(name)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _make_outcome(
        status: int,
        body: dict[str, Any],
        *,
        succeeded: list[str],
        counts: dict[str, int],
        deepseek_status_val: int | None = None,
        usage: dict[str, Any] | None = None,
        include_ds_flags: bool = False,
    ) -> HybridSearchOutcome:
        return HybridSearchOutcome(
            status=status,
            body=body,
            query=query,
            mode=eff_mode,
            backends_succeeded=succeeded,
            backends_failed=backends_failed,
            backend_counts=counts,
            deepseek_status=ds_status if deepseek_status_val is None else deepseek_status_val,
            deepseek_auth_failed=ds_auth_failed if include_ds_flags else False,
            deepseek_skipped_cooldown=ds_cooled if include_ds_flags else False,
            usage=usage,
        )

    # Pure deepseek mode propagates upstream error faithfully.
    if eff_mode == "deepseek":
        if ds_status == 200 and isinstance(ds_raw_body, dict):
            return _make_outcome(
                200,
                ds_raw_body,
                succeeded=["deepseek"],
                counts={"deepseek": len(results_by_backend.get("deepseek", ()))},
                deepseek_status_val=200,
                usage=ds_usage,
            )
        err_status = ds_status if ds_status and ds_status >= 400 else (403 if ds_cooled else 502)
        ds_err = backends_failed.get("deepseek", "unavailable")
        err_body = (
            ds_raw_body
            if isinstance(ds_raw_body, dict)
            else {
                "error": {
                    "message": f"ecogym gateway: deepseek search failed ({ds_err})",
                    "type": "ecogym_gateway",
                }
            }
        )
        return _make_outcome(err_status, err_body, succeeded=[], counts={}, include_ds_flags=True)

    # Hybrid / Free mode: interleave DeepSeek (if succeeded) + optional web APIs + free academic & web sources
    priority_order = (
        "deepseek",
        "tavily",
        "brave",
        "serper",
        "searxng",
        "openalex",
        "crossref",
        "semanticscholar",
        "arxiv",
        "pubmed",
        "europepmc",
        "github",
        "huggingface",
        "pypi",
        "duckduckgo",
        "wikipedia",
    )
    merged = merge_search_results(results_by_backend, order=priority_order, max_results=max_results)
    backend_counts = {k: len(v) for k, v in results_by_backend.items() if v}

    if not backends_succeeded and backends_failed and query:
        return _make_outcome(
            503,
            {
                "error": {
                    "message": f"ecogym gateway: all search backends failed ({backends_failed})",
                    "type": "ecogym_gateway",
                }
            },
            succeeded=[],
            counts={},
            include_ds_flags=True,
        )

    ordered_succeeded = [b for b in priority_order if b in backends_succeeded] + [
        b for b in backends_succeeded if b not in priority_order
    ]
    response_body = build_anthropic_search_response(
        merged,
        query=query,
        model=req_model,
        backends_succeeded=ordered_succeeded,
        usage=ds_usage,
    )
    outcome = _make_outcome(
        200,
        response_body,
        succeeded=ordered_succeeded,
        counts=backend_counts,
        usage=ds_usage,
        include_ds_flags=True,
    )
    if query and merged:
        with _CACHE_LOCK:
            _SEARCH_CACHE[cache_key] = (time.monotonic() + CACHE_TTL_SECONDS, outcome)
            _SEARCH_CACHE.move_to_end(cache_key)
            while len(_SEARCH_CACHE) > CACHE_MAX_ENTRIES:
                _SEARCH_CACHE.popitem(last=False)
    return outcome


__all__ = [
    "DISABLE_WEB_SEARCH_ENV",
    "SEARCH_MODES",
    "SEARCH_MODE_ENV",
    "HybridSearchOutcome",
    "SearchResult",
    "build_anthropic_search_response",
    "clear_search_state",
    "execute_hybrid_search",
    "extract_query_from_anthropic_request",
    "extract_results_from_anthropic_body",
    "is_backend_cooled_down",
    "is_deepseek_search_cooled_down",
    "mark_backend_rate_limited",
    "mark_deepseek_search_auth_broken",
    "merge_search_results",
    "resolve_search_mode",
    "web_search_disabled",
]
