"""Model routes: which API answers an agent's model calls.

A model is named ``<provider>/<model>``: a provider route of the user's DSH
(the ``llm-pi-ai`` section of ``$DSH_HOME/settings.yaml``, as DSH's own model
picker lists it) and one of its models, or ``deepseek-official`` for
DeepSeek's own API. A bare DeepSeek model id (``deepseek-v4-pro``) means
``deepseek-official/<id>``.

Agents never call a provider themselves. The session's gateway forwards to
the route's ``baseURL`` with the key its ``apiKeyEnv`` names, resolved on the
host (``ecogym.kernel.secrets``: the environment, then DSH's credential
store), and adds the route's ``headers`` there too; the sandbox only ever
holds a per-session token. Routes on the ``openai-completions`` protocol
with a ``baseURL`` and a ``models`` list can run, because their replies are
assembled into trajectories; other routes are listed with the reason they
cannot. Settings are read with DSH's own YAML parser (a ``node`` next to
``dsh``), again whenever the file changes. Settings can list a model the key
may not use, so ``probe`` sends one tiny request before a run starts;
``answers`` sends it during a run, to tell an outage from one failed session.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..kernel.secrets import has_secret, resolve_secret

DEEPSEEK = "deepseek-official"
DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_KEY = "DEEPSEEK_API_KEY"
DEEPSEEK_MODELS = ("deepseek-v4-pro", "deepseek-v4-flash", "deepseek-flash")  # DSH lists the rest itself
DEEPSEEK_MODEL = re.compile(r"^deepseek-[a-z0-9.-]{1,40}$")
SUPPORTED_API = "openai-completions"
PROVIDER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/+-]{0,127}$")
DEFAULT_ROUTE_MAX_TOKENS = 32_768  # keep pi-ai custom routes bounded (DSH 0.2 defaults to 128k, amplifying loops)
SESSION_FIELDS_DROPPED = ("apiKeyEnv", "baseURL", "headers", "models", "modelOverrides", "reasoning")
READ_SCRIPT = r"""
const [root, file] = process.argv.slice(1);
const fs = require("node:fs");
let text;
try {
  text = fs.readFileSync(file, "utf8");
} catch (error) {
  if (error.code === "ENOENT") { process.stdout.write("{}"); process.exit(0); }
  throw error;
}
const YAML = require("node:module").createRequire(require("node:path").join(root, "package.json"))("yaml");
const jsTag = { tag: "!!js", resolve: (str) => str };
const value = YAML.parse(text, { customTags: [jsTag] }) || {};
let providers = {};
let def = null;
if (Array.isArray(value)) {
  const walk = (entries) => {
    for (const entry of entries) {
      if (!entry || typeof entry !== "object") continue;
      if (Array.isArray(entry.insert)) walk(entry.insert);
      if (entry.disabled) continue;
      if (entry.id === "llm-pi-ai" && entry.config && typeof entry.config.providers === "object") {
        providers = { ...providers, ...entry.config.providers };
      } else if (entry.id === "agent-default-model" && entry.config && typeof entry.config === "object") {
        def = entry.config;
      }
    }
  };
  walk(value);
} else if (typeof value === "object") {
  providers = (value["llm-pi-ai"] || {}).providers || {};
  def = value["agent-default-model"] || null;
}
process.stdout.write(JSON.stringify({ providers, default: def }));
"""


class ModelError(ValueError):
    """A model reference that cannot run: unknown route or model, unsupported protocol, missing key."""


@dataclass(frozen=True, slots=True)
class Route:
    provider: str
    name: str
    api: str
    base_url: str
    key_env: str
    models: tuple[str, ...]  # empty for deepseek-official: any DeepSeek model id
    profile: dict[str, Any] = field(default_factory=dict)  # the user's settings for the route
    headers: dict[str, str] = field(default_factory=dict)  # sent upstream by the gateway, never to the sandbox
    problem: str = ""  # why the route cannot run, or ""

    def effective_max_tokens(self, model: str) -> int:
        """The ``maxTokens`` reservation used by real sessions for ``model`` on this route."""

        entries = [
            entry for entry in self.profile.get("models") or []
            if isinstance(entry, dict) and entry.get("id") == model
        ]
        raw = entries[0].get("maxTokens") if entries else None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            return int(raw)
        return DEFAULT_ROUTE_MAX_TOKENS

    def session_profile(self, model: str, effort: str, base_url: str, key_env: str) -> dict[str, Any]:
        """The route as one agent session sees it: only ``model``, through the gateway, with a session key."""

        entries = [entry for entry in self.profile.get("models") or [] if isinstance(entry, dict)
                   and entry.get("id") == model] or [{"id": model}]
        chosen = dict(entries[0])
        chosen.setdefault("maxTokens", self.effective_max_tokens(model))
        body = {key: value for key, value in self.profile.items() if key not in SESSION_FIELDS_DROPPED}
        body.update({"displayName": self.name, "api": self.api, "baseURL": base_url, "apiKeyEnv": key_env,
                     "models": [chosen]})
        efforts = chosen.get("reasoningEfforts")
        if isinstance(efforts, dict) and effort in efforts:  # pi-ai refuses a level the model does not declare
            body["reasoning"] = effort
        return body


def _active_profile() -> str:
    configured = os.environ.get("ECOGYM_DSH_PROFILE", "").strip()
    if configured:
        return configured
    settings = os.environ.get("ECOGYM_DSH_SETTINGS")
    path = Path(settings).expanduser() if settings else Path.home() / ".ecogym" / "dsh-plugin.json"
    try:
        profile = json.loads(path.read_text(encoding="utf-8")).get("profile")
        if isinstance(profile, str) and profile.strip():
            return profile.strip()
    except (OSError, ValueError, AttributeError):
        pass
    return "web"


def settings_path() -> Path:
    """DSH's provider settings: legacy ``settings.yaml``, else DSH 0.2+'s profile ``cordis.patch.yml``."""

    home = Path(os.environ.get("DSH_HOME") or Path.home() / ".dsh").expanduser()
    legacy = home / "settings.yaml"
    if legacy.is_file():
        return legacy
    profile_patch = home / "profiles" / _active_profile() / "cordis.patch.yml"
    if profile_patch.is_file():
        return profile_patch
    imported = home / "settings.yaml.imported"
    if imported.is_file():
        return imported
    return profile_patch


def _dsh_tools() -> tuple[str, Path]:
    """The node that runs dsh, and dsh's package root (its node_modules hold the YAML parser)."""

    dsh = os.environ.get("ECOGYM_DSH_BIN") or shutil.which("dsh")
    if not dsh:
        raise ModelError("dsh not found; install DeepSeek Harness or set ECOGYM_DSH_BIN")
    script = Path(dsh).expanduser().resolve()
    root = next((parent for parent in script.parents if (parent / "package.json").is_file()), None)
    node = shutil.which("node", path=str(Path(dsh).expanduser().parent)) or shutil.which("node")
    if root is None or node is None:
        raise ModelError(f"cannot find node or the dsh package next to {dsh}")
    return node, root


_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def dsh_settings() -> dict[str, Any]:
    """``{"providers": {...}, "default": {...} | None}`` from DSH's settings file (cached until it changes)."""

    path = settings_path()
    try:
        stat = path.stat()
        stamp = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {"providers": {}, "default": None}
    with _CACHE_LOCK:
        if _CACHE.get("stamp") != stamp:
            node, root = _dsh_tools()
            done = subprocess.run([node, "-e", READ_SCRIPT, str(root), str(path)], capture_output=True, text=True,
                                  timeout=60, stdin=subprocess.DEVNULL)
            if done.returncode != 0:
                raise ModelError(f"cannot read {path}: {done.stderr.strip()[-500:]}")
            _CACHE.update(stamp=stamp, value=json.loads(done.stdout or "{}"))
        return _CACHE["value"]


def _route(provider: str, profile: Any) -> Route:
    if not isinstance(profile, dict):
        return Route(provider, provider, "", "", "", (), problem="DSH 设置里这个提供方的配置不是映射")
    models = tuple(str(entry["id"]) for entry in profile.get("models") or []
                   if isinstance(entry, dict) and isinstance(entry.get("id"), str))
    headers = {str(key): str(value) for key, value in (profile.get("headers") or {}).items()} \
        if isinstance(profile.get("headers"), dict) else {}
    api, base_url = str(profile.get("api") or ""), str(profile.get("baseURL") or "")
    problem = ""
    if api != SUPPORTED_API:
        problem = f"接口是 {api or 'pi-ai 内置目录'}，ecogym 目前只能转发 {SUPPORTED_API}"
    elif urlparse(base_url).scheme not in ("http", "https") or not urlparse(base_url).hostname:
        problem = "DSH 设置里没有 baseURL"
    elif not models:
        problem = "DSH 设置里没有列出模型"
    elif not profile.get("apiKeyEnv"):
        problem = "DSH 设置里没有 apiKeyEnv"
    return Route(provider, str(profile.get("displayName") or provider), api, base_url,
                 str(profile.get("apiKeyEnv") or ""), models, profile, headers, problem)


def routes() -> dict[str, Route]:
    """deepseek-official and every provider route of the DSH settings, runnable or not."""

    found = {DEEPSEEK: Route(DEEPSEEK, "DeepSeek", "deepseek", DEEPSEEK_URL, DEEPSEEK_KEY, ())}
    for provider, profile in sorted((dsh_settings().get("providers") or {}).items()):
        if provider != DEEPSEEK and PROVIDER.match(str(provider)):
            found[str(provider)] = _route(str(provider), profile)
    return found


def canonical(ref: str) -> str:
    """``provider/model`` of a reference (``ModelError`` when it is not one): one name per model."""

    return "/".join(split(ref))


def split(ref: str) -> tuple[str, str]:
    """``(provider, model)`` of a reference; a bare DeepSeek id is deepseek-official's."""

    ref = str(ref).strip()
    provider, slash, model = ref.partition("/")
    if not slash:
        if DEEPSEEK_MODEL.match(ref):
            return DEEPSEEK, ref
        raise ModelError(f"model {ref!r}: write <provider>/<model>, e.g. deepseek-official/deepseek-v4-pro")
    if not PROVIDER.match(provider) or not MODEL.match(model):
        raise ModelError(f"model {ref!r} is not <provider>/<model>")
    return provider, model


def resolve(ref: str) -> tuple[Route, str]:
    """The route and model id of a reference that can run here; ``ModelError`` says why not."""

    provider, model = split(ref)
    if provider == DEEPSEEK:
        if not DEEPSEEK_MODEL.match(model):
            raise ModelError(f"{model!r} is not a DeepSeek model id")
        return routes()[DEEPSEEK], model
    route = routes().get(provider)
    if route is None:
        raise ModelError(f"no provider {provider!r} in {settings_path()} (llm-pi-ai.providers)")
    if route.problem:
        raise ModelError(f"{provider}: {route.problem}")
    if model not in route.models:
        raise ModelError(f"{provider} has no model {model!r}; it lists {', '.join(route.models)}")
    return route, model


def check(ref: str) -> str:
    """Fail unless ``ref`` can run now (route, model and key); returns the canonical ``provider/model``."""

    route, model = resolve(ref)
    if not has_secret(route.key_env):
        raise ModelError(f"{route.provider}: no {route.key_env} in the environment or DSH's credential store "
                         "(~/.dsh/.credentials.yaml)")
    return f"{route.provider}/{model}"


PROBE_REFUSED = (401, 403, 404)  # bad key, no access to the model, unknown model: no session could get a reply
QUOTA_RECOVERY_CONTEXT_CHARS = 16_000  # realistic first-turn prompt size so recovery probes test real pre-auth balance
# match real session maxTokens reservation (DEFAULT_ROUTE_MAX_TOKENS=32,768) so residual micro-balances cannot pass
QUOTA_RECOVERY_MAX_TOKENS = DEFAULT_ROUTE_MAX_TOKENS


def quota_probe_max_tokens(ref: str) -> int:
    """Return the route's real ``maxTokens`` reservation for quota recovery probes."""

    try:
        route, model = resolve(ref)
    except ModelError:
        return QUOTA_RECOVERY_MAX_TOKENS
    return route.effective_max_tokens(model)

_PERMANENT_QUOTA_CODES = frozenset({
    "quota_exceeded",
    "insufficient_quota",
    "insufficient_balance",
    "insufficient_credit",
    "insufficient_credits",
    "insufficient_funds",
    "billing_hard_limit_reached",
    "billing_not_active",
    "account_deactivated",
    "credit_balance_too_low",
    "balance_insufficient",
    "out_of_credits",
    "arrearage",
    "overdue_payment",
    "payment_required",
})
_PERMANENT_QUOTA_PHRASES = (
    "not enough ink-point balance",
    "ink-point balance",
    "ink point balance",
    "quota_exceeded",
    "insufficient_quota",
    "insufficient quota",
    "exceeded your current quota",
    "exceeded your quota",
    "insufficient_balance",
    "insufficient balance",
    "balance is insufficient",
    "balance not enough",
    "not enough balance",
    "credit balance is too low",
    "out of credits",
    "insufficient credits",
    "insufficient credit",
    "insufficient funds",
    "billing hard limit",
    "check your plan and billing",
    "check your billing",
    "billing details",
    "payment required",
    "余额不足",
    "欠费",
)
_INTERNAL_GATEWAY_429_MARKERS = (
    "session quota exhausted",
    "local upstream queue busy",
)


def _extract_error_json(text: str) -> dict[str, Any] | None:
    """Parse JSON error payload directly or from a prefixed string like ``'429: {\"error\": ...}'``."""

    raw = text.strip()
    if not raw:
        return None
    candidates = [raw]
    brace = raw.find("{")
    if brace > 0:
        candidates.append(raw[brace:])
    for candidate in candidates:
        with contextlib.suppress(ValueError):
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
    return None


def is_quota_exhausted_error(status: int | None = None, body_or_error: str | None = None) -> bool:
    """Classify permanent upstream billing/quota exhaustion distinctly from transient RPM/TPM rate limiting.

    Explicitly ignores EcoGym's own synthetic gateway 429 messages (``session quota exhausted``,
    ``local upstream queue busy``) and transient rate-limit replies (``rate_limit_exceeded``,
    ``Too Many Requests``).
    """

    text = str(body_or_error or "")
    low = text.casefold()
    if any(marker in low for marker in _INTERNAL_GATEWAY_429_MARKERS):
        return False
    if status == 402:
        return True
    if status is not None and status not in (402, 429, 403):
        return False
    parsed = _extract_error_json(text)
    codes: set[str] = set()
    msg_parts: list[str] = [low]
    if isinstance(parsed, dict):
        err_obj = parsed.get("error")
        containers = [parsed]
        if isinstance(err_obj, dict):
            containers.append(err_obj)
        elif isinstance(err_obj, str):
            msg_parts.append(err_obj.casefold())
        for obj in containers:
            for key in ("code", "type", "error_code", "reason"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    codes.add(val.strip().casefold())
            msg = obj.get("message")
            if isinstance(msg, str) and msg.strip():
                msg_parts.append(msg.casefold())
    if codes & _PERMANENT_QUOTA_CODES:
        return True
    combined_msg = " ".join(msg_parts)
    return any(phrase in combined_msg for phrase in _PERMANENT_QUOTA_PHRASES)


def _refused(code: int, detail: str) -> bool:
    """Whether a test request's error means no session could get a reply now: a refusal (``PROBE_REFUSED``), or
    a 400 about the one tool every agent call carries. On 2026-11-02 pjlab answered every call 400 '"auto" tool
    choice requires --enable-auto-tool-choice' for an hour; evo:d62a09136dac started then, and its evolver
    failed on its first call. Until 0.6.0 the probe only noted such a 400 and let a run start."""

    return code in PROBE_REFUSED or (code == 400 and "tool" in detail.casefold())
PROBE_TOOL = {"type": "function", "function": {"name": "echo", "description": "Repeat a word.",
                                               "parameters": {"type": "object",
                                                              "properties": {"word": {"type": "string"}},
                                                              "required": ["word"]}}}


DNS_RETRY_SLEEP = 0.25


def _is_dns_error(error: BaseException) -> bool:
    if isinstance(error, socket.gaierror):
        return True
    return isinstance(error, urllib.error.URLError) and isinstance(error.reason, socket.gaierror)


def _open_with_dns_retry(
    opener: urllib.request.OpenerDirector,
    request: urllib.request.Request,
    *,
    timeout: float,
) -> Any:
    """Open an upstream test request, retrying once on transient resolver ``gaierror`` blips."""

    try:
        return opener.open(request, timeout=timeout)
    except (urllib.error.URLError, socket.gaierror) as error:
        if not _is_dns_error(error):
            raise
        time.sleep(DNS_RETRY_SLEEP)
        return opener.open(request, timeout=timeout)


def _message(text: str) -> str:
    try:
        body = json.loads(text)
        error = body.get("error") if isinstance(body, dict) else None
        found = error.get("message") if isinstance(error, dict) else error if isinstance(error, str) else None
        if found:
            return str(found)[:300]
    except ValueError:
        pass
    return text.strip()[:300]


def probe(
    ref: str,
    *,
    timeout: float = 20.0,
    context_chars: int = 0,
    max_tokens: int = 16,
) -> str:
    """Send the model one tiny request from the host, as the gateway would; ``ModelError`` if it is refused.

    Settings can list a model the key may not use (the provider answers 403 to every call), which only a
    real request reveals. Refusals (401, 403, 404, and a 400 about tools: ``_refused``) raise with the
    provider's message; anything else (rate limits, outages, parameters a provider dislikes) passes with a
    note, since sessions retry those. The request carries one tool, as every agent call does: a provider
    whose tool calling is misconfigured (on 2026-11-02 one answered 400 "auto tool choice requires
    --enable-auto-tool-choice" for an hour) shows it only then.
    """

    route, model = resolve(ref)
    request, opener = _test_request(route, model, context_chars=context_chars, max_tokens=max_tokens)
    try:
        with _open_with_dns_retry(opener, request, timeout=timeout):
            pass  # accepted: closing drops the rest of the stream
        return "ok"
    except urllib.error.HTTPError as error:
        with contextlib.closing(error):
            raw_text = error.read(4000).decode("utf-8", "replace")
            detail = _message(raw_text)
        if _refused(error.code, detail) and not is_quota_exhausted_error(error.code, raw_text):
            raise ModelError(f"{route.provider}/{model}: the provider refused a test request ({error.code} "
                             f"{detail}); choose another model or check the key's access") from None
        if is_quota_exhausted_error(error.code, raw_text):
            return f"test request answered {error.code}: quota_exhausted: {detail}"
        return f"test request answered {error.code}: {detail}"
    except (OSError, ValueError, http.client.HTTPException) as error:
        return f"test request failed: {type(error).__name__}: {error}"


def _test_request(
    route: Route,
    model: str,
    *,
    context_chars: int = 0,
    max_tokens: int = 16,
) -> tuple[urllib.request.Request, urllib.request.OpenerDirector]:
    """One streamed chat request with one tool, as every agent call carries, and the opener to send it."""

    if not has_secret(route.key_env):
        raise ModelError(f"{route.provider}: no {route.key_env} in the environment or DSH's credential store")
    prompt = "ping"
    if context_chars > 0:
        unit = "obs_row x0=21.4 x1=72.5 x2=610.0 x3=185.2 x4=42.1\n"
        prompt = (unit * max(1, context_chars // len(unit))) + "\nReply with OK."
    # streamed: the status arrives before any (possibly slow) reasoning
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "stream": True, "tools": [PROBE_TOOL]}).encode()
    request = urllib.request.Request(route.base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", **route.headers,
                                              "Authorization": f"Bearer {resolve_secret(route.key_env)}"})
    proxy = os.environ.get("ECOGYM_UPSTREAM_PROXY")
    return request, urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}
                                                                            if proxy else {}))


ANSWER_BYTES = 65_536  # read at most this much of a test reply


def _object(text: str) -> dict[str, Any] | None:
    with contextlib.suppress(ValueError):
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    return None


_TEXT_PAYLOAD_KEYS = ("content", "reasoning_content", "reasoning", "reasoning_text")


def _content_has_payload(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict):
                if item.get("type") in ("tool_use", "server_tool_use", "tool_call"):
                    return True
                for key in ("text", "thinking", "content"):
                    piece = item.get(key)
                    if isinstance(piece, str) and piece.strip():
                        return True
    return False


def _choice_has_payload(obj: dict[str, Any] | None) -> bool:
    """Return True only when a chat completion chunk/body carries substantive reply payload.

    Matches ``gateway._is_valid_model_reply`` so empty ``delta: {}`` / role-only 200 keepalive
    responses are rejected as ``"down"`` rather than masking degraded-empty outages.
    """

    if not isinstance(obj, dict):
        return False
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for container_key in ("delta", "message"):
            container = choice.get(container_key)
            if not isinstance(container, dict):
                continue
            for key in _TEXT_PAYLOAD_KEYS:
                if _content_has_payload(container.get(key)):
                    return True
            tool_calls = container.get("tool_calls")
            if isinstance(tool_calls, list) and any(isinstance(tc, dict) and tc for tc in tool_calls):
                return True
            fn_call = container.get("function_call")
            if isinstance(fn_call, dict) and fn_call:
                return True
        if isinstance(choice.get("text"), str) and choice["text"].strip():
            return True
    return False


def answers(
    ref: str,
    *,
    timeout: float = 30.0,
    context_chars: int = 0,
    max_tokens: int = 16,
    quota_probe: bool = False,
) -> tuple[str, str]:
    """Whether the model answers a test request now: ``("ok" | "down" | "refused", what happened)``.

    Stricter than ``probe``: the reply must carry a choice, streamed (or as one JSON object from a provider that
    ignores ``stream``), within ``timeout`` seconds in all; on 2026-11-02 a gateway answered 200 with an empty body
    for an hour. ``refused``: no wait can help (401, 403 or 404, an unknown route or model, no key); ``down``:
    anything else (5xx, 429, 402 billing/quota exhaustion, network errors, empty or slow replies). When
    ``quota_probe=True``, bumps ``context_chars`` and ``max_tokens`` to realistic turn pre-auth sizes
    (``QUOTA_RECOVERY_CONTEXT_CHARS``, ``QUOTA_RECOVERY_MAX_TOKENS``) so residual micro-balances cannot
    falsely clear a billing outage. The loop asks this after an episode or an evolver got no reply, to tell an
    outage (wait for the service) from one failed session (retry it). Never raises.
    """

    started = time.monotonic()
    try:
        route, model = resolve(ref)
        eff_context_chars = (
            max(int(context_chars), QUOTA_RECOVERY_CONTEXT_CHARS) if quota_probe else int(context_chars)
        )
        eff_max_tokens = (
            max(int(max_tokens), route.effective_max_tokens(model)) if quota_probe else int(max_tokens)
        )
        request, opener = _test_request(
            route, model, context_chars=eff_context_chars, max_tokens=eff_max_tokens
        )
        with _open_with_dns_retry(opener, request, timeout=timeout) as response:
            lines: list[bytes] = []
            seen, streamed, problem = 0, False, ""
            for raw in response:
                seen += len(raw)
                if seen > ANSWER_BYTES:
                    break
                if time.monotonic() - started > timeout:  # each read has its own timeout; the reply as a whole too
                    return "down", f"no choice within {timeout:.0f} seconds"
                lines.append(raw)
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                streamed = True
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = _object(data)
                if _choice_has_payload(chunk):
                    return "ok", "ok"
                if chunk and chunk.get("error") and not problem:
                    problem = _message(data)
        text = b"".join(lines).decode("utf-8", "replace")
        if not streamed and _choice_has_payload(_object(text)):
            return "ok", "ok"
        if not text.strip():
            return "down", "the reply was empty"
        return "down", f"the reply had no substantive choice payload ({problem or _message(text)})"
    except urllib.error.HTTPError as error:  # a 400 about tools mid-run is waited out: that one lasted an hour
        with contextlib.closing(error):
            raw_text = error.read(4000).decode("utf-8", "replace")
            msg = _message(raw_text)
        if is_quota_exhausted_error(error.code, raw_text):
            return "down", f"quota_exhausted ({error.code}): {msg}"
        detail = f"answered {error.code}: {msg}"
        return ("refused" if error.code in PROBE_REFUSED else "down"), detail
    except (ModelError, LookupError) as error:  # no such route or model, no key (SecretMissing is a LookupError)
        return "refused", f"{type(error).__name__}: {error}"[:300]
    except (OSError, ValueError, http.client.HTTPException) as error:
        return "down", f"{type(error).__name__}: {error}"[:300]


def describe() -> dict[str, Any]:
    """Every route for a model picker: names, protocol, endpoint host, key state, models; no secrets."""

    try:
        found, error = routes(), ""
    except ModelError as problem:
        found, error = {DEEPSEEK: Route(DEEPSEEK, "DeepSeek", "deepseek", DEEPSEEK_URL, DEEPSEEK_KEY, ())}, str(problem)
    items = []
    for route in found.values():
        key = bool(route.key_env) and has_secret(route.key_env)
        problem = route.problem or ("" if key else f"缺少 {route.key_env or 'API key'}")
        items.append({"provider": route.provider, "name": route.name, "api": route.api,
                      "host": urlparse(route.base_url).hostname or "", "key_env": route.key_env,
                      "key_configured": key, "runnable": not problem, "problem": problem,
                      "models": list(route.models or DEEPSEEK_MODELS)})
    default = None if error else dsh_settings().get("default")
    return {"routes": items, "dsh_default": default, "settings": str(settings_path()), "error": error}


__all__ = ["DEEPSEEK", "DEEPSEEK_KEY", "DEEPSEEK_URL", "DEFAULT_ROUTE_MAX_TOKENS",
           "QUOTA_RECOVERY_CONTEXT_CHARS", "QUOTA_RECOVERY_MAX_TOKENS",
           "ModelError", "Route", "answers", "canonical", "check", "describe", "dsh_settings",
           "is_quota_exhausted_error", "probe", "quota_probe_max_tokens", "resolve", "routes",
           "settings_path", "split"]
