// @ecogym/dsh-plugin, host half.
//
// Starts the ecogym service (`python -m ecogym serve --port 0 --exit-with-stdin`) when DSH starts and stops it
// when DSH stops, and serves its JSON API to the browser at /api/ecogym/* (same origin as the DSH web app).
// Requests pass DSH's own /api checks first (Host/Origin fence and the browser login cookie); the bearer token
// the service needs never leaves this process. The browser half (client.js) adds the 生态进化 panel.
//
// Settings, from the plugin row's config if it names a python, else from ~/.ecogym/dsh-plugin.json
// ($ECOGYM_DSH_SETTINGS overrides the path), which `ecogym dsh install` writes; read again on every start:
//   python       interpreter with ecogym installed (required in local mode)
//   home         ECOGYM_HOME: ledger, harness store, trajectories (default: ecogym's own default, ~/.ecogym)
//   ledger       ledger file (default: <home>/ledger.sqlite3)
//   env          extra environment for the service, e.g. ECOGYM_DATA_ROOT
//   remote_url   optional remote `ecogym serve` URL (e.g. a Colab cloudflared HTTPS tunnel); when set, the
//                plugin does not spawn a local Python process and forwards /api/ecogym/* to the remote host
//   remote_token optional Bearer token for the remote `ecogym serve` instance
//   remote_proxy optional HTTP proxy URL (e.g. http://127.0.0.1:7890) for connecting to remote_url;
//                defaults to ECOGYM_REMOTE_PROXY / HTTPS_PROXY / HTTP_PROXY, or macOS system proxy (`scutil --proxy`)

import { execFileSync, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";
import { isIP } from "node:net";
import { homedir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { connect as tlsConnect } from "node:tls";

export const name = "ecogym";
export const inject = ["webServer"];

export const API = "/api/ecogym";
const LOG_LINES = 300;
const BOOT_FAILURES = 3; // consecutive exits before the service ever got ready: stop retrying until asked
const RESTART_DELAYS_MS = [2_000, 5_000, 15_000, 30_000, 60_000];
const STOP_GRACE_MS = 40_000; // the service stops its agents first (up to ~30 s)
const CONNECT_TIMEOUT_MS = 30_000;
const PROXY_TIMEOUT_MS = 300_000;
const MAX_BODY_BYTES = 2 * 1024 * 1024;
const HOP = ["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
  "transfer-encoding", "upgrade"];
const REQUEST_DROP = new Set([...HOP, "authorization", "content-length", "cookie", "expect", "host", "origin",
  "referer"]);
const RESPONSE_DROP = new Set([...HOP, "set-cookie"]);

function now() {
  return new Date().toISOString();
}

function stringEnv(value) {
  const env = {};
  if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(key) && item !== undefined && item !== null) env[key] = String(item);
    }
  }
  return env;
}

function eachLine(stream, onLine) {
  let rest = "";
  stream.setEncoding("utf8");
  stream.on("data", (chunk) => {
    rest += chunk;
    const lines = rest.split(/\r?\n/);
    rest = lines.pop() ?? "";
    for (const line of lines) onLine(line);
  });
  stream.on("end", () => {
    if (rest) onLine(rest);
    rest = "";
  });
}

export function settingsPath(env = process.env) {
  return env.ECOGYM_DSH_SETTINGS || join(homedir(), ".ecogym", "dsh-plugin.json");
}

function readSettings(path) {
  try {
    const value = JSON.parse(readFileSync(path, "utf8"));
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
  } catch {
    return {};
  }
}

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

function parseHttpProxy(raw) {
  const text = typeof raw === "string" ? raw.trim() : "";
  if (!text) return null;
  let parsed;
  try {
    parsed = new URL(text.includes("://") ? text : `http://${text}`);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:") return null;
  const auth = parsed.username || parsed.password
    ? Buffer.from(`${decodeURIComponent(parsed.username)}:${decodeURIComponent(parsed.password)}`).toString("base64")
    : "";
  return {
    origin: parsed.origin,
    hostname: parsed.hostname,
    port: parsed.port ? Number(parsed.port) : 80,
    auth,
  };
}

function detectMacSystemProxy() {
  if (process.platform !== "darwin") return null;
  try {
    const out = execFileSync("scutil", ["--proxy"], { encoding: "utf8", timeout: 2000 });
    const pick = (enableKey, hostKey, portKey) => {
      if (!new RegExp(`^\\s*${enableKey}\\s*:\\s*1\\s*$`, "m").test(out)) return null;
      const host = new RegExp(`^\\s*${hostKey}\\s*:\\s*(\\S+)\\s*$`, "m").exec(out)?.[1];
      const port = new RegExp(`^\\s*${portKey}\\s*:\\s*(\\d+)\\s*$`, "m").exec(out)?.[1];
      return host && port ? parseHttpProxy(`http://${host}:${port}`) : null;
    };
    return pick("HTTPSEnable", "HTTPSProxy", "HTTPSPort") || pick("HTTPEnable", "HTTPProxy", "HTTPPort");
  } catch {
    return null;
  }
}

function resolveRemoteProxy(targetHostname, explicitProxy) {
  if (LOOPBACK_HOSTS.has(String(targetHostname || "").toLowerCase())) return null;
  if (typeof explicitProxy === "string" && explicitProxy.trim().toLowerCase() === "none") return null;
  const candidates = [
    explicitProxy,
    process.env.ECOGYM_REMOTE_PROXY,
    process.env.HTTPS_PROXY,
    process.env.https_proxy,
    process.env.HTTP_PROXY,
    process.env.http_proxy,
    process.env.ALL_PROXY,
    process.env.all_proxy,
  ];
  for (const item of candidates) {
    const parsed = parseHttpProxy(item);
    if (parsed) return parsed;
  }
  return detectMacSystemProxy();
}

function parseRemote(rawUrl, rawToken, rawProxy) {
  const text = typeof rawUrl === "string" ? rawUrl.trim() : "";
  if (!text) return null;
  let parsed;
  try {
    parsed = new URL(text);
  } catch {
    return { error: `无效的远程后端地址：${text}` };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { error: `远程后端地址只支持 http:// 或 https://（收到 ${parsed.protocol}）` };
  }
  return {
    origin: parsed.origin,
    protocol: parsed.protocol,
    hostname: parsed.hostname,
    hostHeader: parsed.host,
    port: parsed.port ? Number(parsed.port) : (parsed.protocol === "https:" ? 443 : 80),
    basePath: parsed.pathname.replace(/\/+$/, ""),
    token: typeof rawToken === "string" ? rawToken.trim() : "",
    proxy: resolveRemoteProxy(parsed.hostname, rawProxy),
  };
}

/** Open a TLS socket to ``targetHost:targetPort`` tunnelled via an HTTP CONNECT proxy. */
export function openProxiedTlsSocket(proxy, targetHost, targetPort, timeoutMs, callback, options = {}) {
  const connectReq = httpRequest({
    host: proxy.hostname,
    port: proxy.port,
    method: "CONNECT",
    path: `${targetHost}:${targetPort}`,
    headers: {
      host: `${targetHost}:${targetPort}`,
      ...(proxy.auth ? { "proxy-authorization": `Basic ${proxy.auth}` } : {}),
    },
  });
  const signal = options?.signal;
  let settled = false;
  const cleanupSignal = () => {
    if (signal) signal.removeEventListener("abort", onAbort);
  };
  const fail = (err) => {
    if (settled) return;
    settled = true;
    cleanupSignal();
    callback(err);
  };
  const onTimeout = () => connectReq.destroy(new Error(`proxy CONNECT to ${proxy.origin} timed out`));
  const onAbort = () => connectReq.destroy(new Error(`proxy CONNECT to ${proxy.origin} aborted`));
  connectReq.setTimeout(timeoutMs, onTimeout);
  connectReq.once("error", fail);
  if (signal) {
    if (signal.aborted) {
      onAbort();
      return;
    }
    signal.addEventListener("abort", onAbort, { once: true });
  }
  connectReq.once("connect", (proxyRes, socket, head) => {
    connectReq.setTimeout(0);
    connectReq.removeListener("timeout", onTimeout);
    socket.setTimeout(0);
    cleanupSignal();
    if (settled || signal?.aborted) {
      socket.destroy();
      fail(new Error(`proxy CONNECT to ${proxy.origin} aborted`));
      return;
    }
    if (proxyRes.statusCode !== 200) {
      socket.destroy();
      fail(new Error(`proxy CONNECT ${proxy.origin} failed: HTTP ${proxyRes.statusCode}`));
      return;
    }
    settled = true;
    if (head && head.length) socket.unshift(head);
    const bareHost = String(targetHost || "").replace(/^\[|\]$/g, "");
    const tlsSocket = tlsConnect({
      socket,
      ...(isIP(bareHost) ? {} : { servername: targetHost }),
      ALPNProtocols: ["http/1.1"],
    });
    callback(null, tlsSocket);
  });
  connectReq.end();
}

/** The ecogym service as a child process of DSH (local mode) or a proxy to a remote `ecogym serve` (remote mode). */
export class Sidecar {
  constructor(config = {}) {
    this.config = config && typeof config === "object"
      && (typeof config.python === "string" || typeof config.remote_url === "string" || typeof config.remoteUrl === "string")
      ? config : null;
    this.settings = this.config ? "plugin config" : settingsPath();
    this.remote = null;
    this.remoteError = null;
    this.configure(this.config || readSettings(this.settings));
    this.token = randomBytes(32).toString("base64url");
    this.state = "stopped"; // starting | ready | exited | failed | unconfigured | stopped
    this.child = null;
    this.port = null;
    this.log = [];
    this.bootFailures = 0;
    this.restarts = 0;
    this.startedAt = null;
    this.readyAt = null;
    this.lastExit = null;
    this.timer = null;
    this.stopping = null; // the old service while a restart waits for it to exit
    this.disposed = false;
  }

  configure(values) {
    this.python = typeof values.python === "string" ? values.python : "";
    this.home = typeof values.home === "string" ? values.home : "";
    this.ledger = typeof values.ledger === "string" ? values.ledger : "";
    this.env = stringEnv(values.env);
    const rawConnectTimeout = Number(values.connect_timeout_ms ?? values.connectTimeoutMs);
    this.connectTimeoutMs = Number.isFinite(rawConnectTimeout) && rawConnectTimeout > 0
      ? rawConnectTimeout : CONNECT_TIMEOUT_MS;
    const rawUrl = values.remote_url ?? values.remoteUrl ?? process.env.ECOGYM_REMOTE_URL ?? "";
    const rawToken = values.remote_token ?? values.remoteToken ?? process.env.ECOGYM_REMOTE_TOKEN ?? "";
    const rawProxy = values.remote_proxy ?? values.remoteProxy ?? "";
    const parsed = parseRemote(rawUrl, rawToken, rawProxy);
    if (parsed && parsed.error) {
      this.remote = null;
      this.remoteError = parsed.error;
    } else {
      this.remote = parsed;
      this.remoteError = null;
    }
  }

  isReady() {
    return this.state === "ready" && (Boolean(this.remote) || Boolean(this.port));
  }

  note(line) {
    this.log.push(line.length > 2000 ? `${line.slice(0, 2000)}…` : line);
    if (this.log.length > LOG_LINES) this.log.splice(0, this.log.length - LOG_LINES);
  }

  start() {
    if (this.disposed || this.child || this.stopping) return;
    if (!this.config) this.configure(readSettings(this.settings));
    if (this.remoteError) {
      this.state = "unconfigured";
      this.note(`[ecogym] ${this.remoteError}（设置来自 ${this.settings}）`);
      return;
    }
    if (this.remote) {
      this.state = "ready";
      this.port = null;
      this.startedAt = now();
      this.readyAt = this.startedAt;
      this.bootFailures = 0;
      this.note(`[ecogym] ${this.startedAt} 远程后端模式：${this.remote.origin}`
        + (this.remote.proxy ? `（经代理 ${this.remote.proxy.origin}）` : ""));
      console.log(`ecogym: remote service proxy ready -> ${this.remote.origin}`
        + (this.remote.proxy ? ` via ${this.remote.proxy.origin}` : ""));
      return;
    }
    if (!this.python || !existsSync(this.python)) {
      this.state = "unconfigured";
      this.note(`[ecogym] 找不到 Python 解释器：${this.python || "（未配置）"}（设置来自 ${this.settings}）。`
        + "在装有 ecogym 的环境中运行 ecogym dsh install。");
      return;
    }
    const env = { ...process.env, ...this.env, ECOGYM_SERVICE_TOKEN: this.token, PYTHONUNBUFFERED: "1" };
    if (this.home) env.ECOGYM_HOME = this.home;
    // Agents run `dsh`; it sits next to the node binary that runs this DSH.
    env.PATH = [dirname(process.execPath), env.PATH || ""].filter(Boolean).join(delimiter);
    const args = ["-m", "ecogym", "serve", "--host", "127.0.0.1", "--port", "0", "--exit-with-stdin"];
    if (this.ledger) args.push("--ledger", this.ledger);
    this.state = "starting";
    this.port = null;
    this.startedAt = now();
    this.readyAt = null;
    this.note(`[ecogym] ${now()} 启动 ${this.python} ${args.join(" ")}`);
    let child;
    try {
      child = spawn(this.python, args, { env, stdio: ["pipe", "pipe", "pipe"], cwd: this.home && existsSync(this.home) ? this.home : undefined });
    } catch (error) {
      this.note(`[ecogym] 无法启动：${error.message}`);
      this.exited(null, null);
      return;
    }
    this.child = child;
    child.stdin.on("error", () => {});
    eachLine(child.stdout, (line) => {
      this.note(line);
      const match = /http:\/\/127\.0\.0\.1:(\d+)\//.exec(line);
      if (match && this.child === child && this.state === "starting") {
        this.port = Number(match[1]);
        this.state = "ready";
        this.readyAt = now();
        this.bootFailures = 0;
        console.log(`ecogym: service ready on 127.0.0.1:${this.port} (pid ${child.pid})`);
      }
    });
    eachLine(child.stderr, (line) => this.note(line));
    child.once("error", (error) => {
      this.note(`[ecogym] 进程错误：${error.message}`);
      if (this.child === child) this.exited(null, null);
    });
    child.once("exit", (code, signal) => {
      if (this.child === child) this.exited(code, signal);
    });
  }

  exited(code, signal) {
    const wasReady = this.state === "ready";
    this.child = null;
    this.port = null;
    this.lastExit = { code, signal, at: now() };
    this.note(`[ecogym] ${now()} 后端退出（code ${code ?? "–"}${signal ? `，signal ${signal}` : ""}）`);
    if (this.disposed) {
      this.state = "stopped";
      return;
    }
    if (!wasReady) this.bootFailures += 1;
    if (this.bootFailures >= BOOT_FAILURES) {
      this.state = "failed";
      console.warn(`ecogym: the service failed to start ${this.bootFailures} times; see the 生态进化 panel`);
      return;
    }
    this.state = "exited";
    const delay = RESTART_DELAYS_MS[Math.min(this.restarts, RESTART_DELAYS_MS.length - 1)];
    this.restarts += 1;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.start();
    }, delay);
    this.timer.unref?.();
  }

  terminate(child) {
    try {
      child.stdin.end();
    } catch {
      // already closed
    }
    child.kill("SIGTERM");
    const hard = setTimeout(() => child.kill("SIGKILL"), STOP_GRACE_MS);
    hard.unref?.();
    child.once("exit", () => clearTimeout(hard));
  }

  /** Restart on request: the running service stops its runs (they can be resumed) and a new one starts. */
  restart() {
    clearTimeout(this.timer);
    this.timer = null;
    this.bootFailures = 0;
    if (this.stopping) return; // a restart already waits for the old service; it starts the new one
    const child = this.child;
    if (!child) {
      this.start();
      return;
    }
    this.child = null;
    this.port = null;
    this.state = "starting";
    this.stopping = child;
    child.once("exit", () => {
      this.stopping = null;
      this.start();
    });
    this.terminate(child);
  }

  stop() {
    this.disposed = true;
    clearTimeout(this.timer);
    this.timer = null;
    const child = this.child;
    this.child = null;
    this.port = null;
    this.state = "stopped";
    if (child) this.terminate(child);
  }

  status() {
    return {
      mode: this.remote ? "remote" : "local",
      remote_url: this.remote ? this.remote.origin : null,
      remote_proxy: this.remote?.proxy ? this.remote.proxy.origin : null,
      state: this.state, pid: this.child?.pid ?? null, python: this.python, home: this.home || null,
      ledger: this.ledger || null, settings: this.settings, started_at: this.startedAt, ready_at: this.readyAt,
      restarts: this.restarts, last_exit: this.lastExit, log: this.log.slice(-80),
    };
  }
}

function sendJson(res, status, value) {
  const body = Buffer.from(JSON.stringify(value));
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8", "content-length": String(body.length),
    "cache-control": "no-store", "x-content-type-options": "nosniff",
  });
  res.end(body);
}

/** DSH's own /api checks: Host/Origin fence plus the browser login. Without them the API stays closed. */
function rejection(ctx, req) {
  const connection = ctx.get?.("connection");
  if (!connection || typeof connection.requestRejection !== "function") return 503;
  return connection.requestRejection(req);
}

/** The request body, or null once it passes MAX_BODY_BYTES (destroys the stream to avoid unbounded draining). */
function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let settled = false;
    req.on("data", (chunk) => {
      if (settled) return;
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        settled = true;
        chunks.length = 0;
        req.pause();
        resolve(null);
      } else {
        chunks.push(chunk);
      }
    });
    req.once("end", () => {
      if (settled) return;
      settled = true;
      resolve(Buffer.concat(chunks));
    });
    req.once("error", (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    });
    req.once("close", () => {
      if (settled) return;
      settled = true;
      reject(new Error("the request was aborted"));
    });
  });
}

async function forward(sidecar, req, res, path) {
  let body; // POST bodies are small JSON: read whole, so the service always gets a Content-Length
  if (req.method === "POST") {
    try {
      body = await readBody(req);
    } catch {
      return undefined; // the browser went away mid-upload
    }
    if (body === null) {
      res.setHeader("connection", "close");
      sendJson(res, 413, { error: "请求体太大" });
      res.once("finish", () => req.destroy());
      return undefined;
    }
  }
  return new Promise((done) => {
    const headers = {};
    for (const [key, value] of Object.entries(req.headers)) {
      if (!REQUEST_DROP.has(key.toLowerCase()) && value !== undefined) headers[key] = value;
    }
    const remote = sidecar.remote;
    const isHttps = Boolean(remote && remote.protocol === "https:");
    const reqFn = isHttps ? httpsRequest : httpRequest;
    const targetHost = remote ? remote.hostname : "127.0.0.1";
    const targetPort = remote ? remote.port : sidecar.port;
    const targetPath = remote ? `${remote.basePath}${path}` : path;
    headers.host = remote ? remote.hostHeader : `127.0.0.1:${sidecar.port}`;
    const authToken = remote ? remote.token : sidecar.token;
    if (authToken) headers.authorization = `Bearer ${authToken}`;
    if (body !== undefined) headers["content-length"] = String(body.length);
    const isEventStream = path === "/api/events" || path.startsWith("/api/events?");
    const reqOpts = { host: targetHost, port: targetPort, method: req.method, path: targetPath, headers };
    let connectAbort = null;
    if (remote && remote.proxy) {
      if (isHttps) {
        // Omit reqOpts.agent: in Node's https.request, agent:false creates a fresh https.Agent whose
        // createConnection overrides reqOpts.createConnection and bypasses the proxy. Leaving agent
        // undefined when createConnection is supplied bypasses https.globalAgent and invokes it directly.
        connectAbort = new AbortController();
        const timeoutMs = sidecar.connectTimeoutMs ?? CONNECT_TIMEOUT_MS;
        reqOpts.createConnection = (_opts, cb) => {
          openProxiedTlsSocket(
            remote.proxy, targetHost, targetPort, timeoutMs, cb, { signal: connectAbort.signal },
          );
        };
      } else {
        reqOpts.host = remote.proxy.hostname;
        reqOpts.port = remote.proxy.port;
        reqOpts.path = `${remote.origin}${targetPath}`;
        if (remote.proxy.auth) headers["proxy-authorization"] = `Basic ${remote.proxy.auth}`;
      }
    }
    const upstream = reqFn(reqOpts, (answer) => {
      const out = {};
      for (const [key, value] of Object.entries(answer.headers)) {
        if (!RESPONSE_DROP.has(key.toLowerCase()) && value !== undefined) out[key] = value;
      }
      if ((answer.headers["content-type"] || "").includes("text/event-stream")) {
        upstream.setTimeout(0);
      }
      res.writeHead(answer.statusCode || 502, out);
      answer.pipe(res);
      const abortDownstream = () => {
        if (!res.writableEnded) res.destroy();
        done();
      };
      answer.once("error", abortDownstream);
      answer.once("aborted", abortDownstream);
      answer.once("end", done);
      answer.once("close", () => {
        if (!answer.complete && !res.writableEnded) res.destroy();
        done();
      });
    });
    if (!isEventStream) {
      upstream.setTimeout(PROXY_TIMEOUT_MS, () => upstream.destroy(new Error("timeout")));
    }
    upstream.once("error", (error) => {
      if (!res.headersSent) sendJson(res, 502, { error: `生态进化后端没有响应：${error.message}` });
      else res.destroy();
      done();
    });
    res.once("close", () => {
      if (!res.writableFinished) {
        connectAbort?.abort();
        upstream.destroy(); // the browser went away: do not keep the backend busy
      }
      done();
    });
    upstream.end(body);
  });
}

async function handle(ctx, sidecar, req, res) {
  let url;
  try {
    url = new URL(req.url || API, "http://dsh.local");
  } catch {
    return sendJson(res, 400, { error: "bad request" });
  }
  if (url.pathname !== API && !url.pathname.startsWith(`${API}/`)) {
    return sendJson(res, 404, { error: "not found" });
  }
  const rest = url.pathname.slice(API.length);
  const denied = rejection(ctx, req);
  if (denied !== undefined) {
    const reason = { 401: "unauthorized", 503: "DSH 的登录检查不可用，生态进化接口保持关闭" }[denied] || "forbidden";
    return sendJson(res, denied, { error: reason });
  }
  if (req.method !== "GET" && req.method !== "POST") return sendJson(res, 405, { error: "method not allowed" });
  const contentLen = req.headers["content-length"] !== undefined ? Number(req.headers["content-length"]) : 0;
  if (!Number.isFinite(contentLen) || contentLen < 0) return sendJson(res, 400, { error: "无效的 Content-Length" });
  if (contentLen > MAX_BODY_BYTES) return sendJson(res, 413, { error: "请求体太大" });
  if (rest === "/_status") return sendJson(res, 200, sidecar.status());
  if (rest === "/_restart") {
    if (req.method !== "POST" || req.headers["x-ecogym"] !== "1") return sendJson(res, 403, { error: "POST with X-Ecogym: 1" });
    sidecar.restart();
    return sendJson(res, 202, sidecar.status());
  }
  if (!sidecar.isReady()) {
    return sendJson(res, 503, { error: "生态进化后端未就绪", backend: sidecar.status() });
  }
  return forward(sidecar, req, res, `/api${rest || "/"}${url.search}`);
}

export function apply(ctx, config = {}) {
  const sidecar = new Sidecar(config || {});
  ctx.effect(() => {
    sidecar.start();
    return () => sidecar.stop();
  }, "ecogym: service");
  ctx.effect(() => ctx.webServer.register({
    kind: "prefix", path: API, handler: (req, res) => handle(ctx, sidecar, req, res),
  }), "ecogym: /api/ecogym");
}
