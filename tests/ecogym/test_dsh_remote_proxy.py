"""Tests for remote DSH plugin proxy configuration (local frontend -> remote Colab/server `ecogym serve`)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ecogym.cli import main as cli_main
from ecogym.web import configure_remote, plugin_dir, status


class DshRemoteProxyTests(unittest.TestCase):
    def test_configure_remote_writes_and_clears_settings_and_protects_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "dsh-plugin.json"
            settings.write_text(json.dumps({"python": "/usr/bin/python3", "home": tmp}), encoding="utf-8")
            with patch.dict(os.environ, {"ECOGYM_DSH_SETTINGS": str(settings)}):
                res = configure_remote(url="https://demo-tunnel.trycloudflare.com/", token="secret-tok-123")
                self.assertEqual(res["mode"], "remote")
                self.assertEqual(res["remote_url"], "https://demo-tunnel.trycloudflare.com")
                self.assertTrue(res["remote_token_configured"])
                self.assertEqual(stat.S_IMODE(settings.stat().st_mode), 0o600)
                saved = json.loads(settings.read_text(encoding="utf-8"))
                self.assertEqual(saved["remote_url"], "https://demo-tunnel.trycloudflare.com")
                self.assertEqual(saved["remote_token"], "secret-tok-123")
                self.assertEqual(saved["python"], "/usr/bin/python3")

                # Invalid scheme rejected
                with self.assertRaises(ValueError):
                    configure_remote(url="ftp://example.com")

                # CLI --off restores local mode and preserves existing local fields
                rc = cli_main(["dsh", "remote", "--off"])
                self.assertEqual(rc, 0)
                cleared = json.loads(settings.read_text(encoding="utf-8"))
                self.assertNotIn("remote_url", cleared)
                self.assertNotIn("remote_token", cleared)
                self.assertEqual(cleared["python"], "/usr/bin/python3")

    def test_status_reports_remote_mode_without_leaking_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "dsh-plugin.json"
            settings.write_text(
                json.dumps({
                    "python": "/usr/bin/python3",
                    "home": tmp,
                    "remote_url": "https://colab-demo.trycloudflare.com",
                    "remote_token": "super-secret-value",
                }),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"ECOGYM_DSH_SETTINGS": str(settings), "DSH_HOME": tmp}):
                st = status(profile="web")
            self.assertEqual(st["mode"], "remote")
            self.assertEqual(st["remote_url"], "https://colab-demo.trycloudflare.com")
            self.assertTrue(st["remote_token_configured"])
            self.assertNotIn("super-secret-value", json.dumps(st))

    def test_plugin_index_js_syntax_and_remote_sidecar(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        index_js = plugin_dir() / "lib" / "index.js"
        subprocess.run([node, "--check", str(index_js)], check=True)
        script = f"""
import assert from "node:assert/strict";
import {{ Sidecar }} from {json.dumps(index_js.as_uri())};

const sc = new Sidecar({{
  remote_url: "https://demo-tunnel.trycloudflare.com/base/",
  remote_token: "tok-xyz",
}});
sc.start();
assert.equal(sc.state, "ready");
assert.equal(sc.isReady(), true);
assert.equal(sc.child, null);
assert.equal(sc.remote.origin, "https://demo-tunnel.trycloudflare.com");
assert.equal(sc.remote.basePath, "/base");
assert.equal(sc.remote.port, 443);
const st = sc.status();
assert.equal(st.mode, "remote");
assert.equal(st.remote_url, "https://demo-tunnel.trycloudflare.com");
assert.equal(JSON.stringify(st).includes("tok-xyz"), false);
sc.stop();
assert.equal(sc.state, "stopped");
console.log("NODE_REMOTE_SIDECAR_OK");
"""
        done = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("NODE_REMOTE_SIDECAR_OK", done.stdout)

    def test_open_proxied_tls_socket_clears_connect_timeout_after_tunnel_established(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        index_js = plugin_dir() / "lib" / "index.js"
        script = f"""
import assert from "node:assert/strict";
import http from "node:http";
import {{ openProxiedTlsSocket }} from {json.dumps(index_js.as_uri())};

const openTunnels = [];
const proxyServer = http.createServer();
proxyServer.on("connect", (req, clientSocket) => {{
  openTunnels.push(clientSocket);
  if (req.url === "hang.example:443") {{
    return; // intentionally stall CONNECT handshake to verify handshake timeout still fires
  }}
  if (req.url === "deny.example:443") {{
    clientSocket.end("HTTP/1.1 407 Proxy Authentication Required\\r\\nContent-Length: 0\\r\\n\\r\\n");
    return;
  }}
  clientSocket.write("HTTP/1.1 200 Connection Established\\r\\n\\r\\n");
}});

await new Promise((resolve) => proxyServer.listen(0, "127.0.0.1", resolve));
const {{ port }} = proxyServer.address();
const proxy = {{ origin: `http://127.0.0.1:${{port}}`, hostname: "127.0.0.1", port, auth: "" }};

try {{
  // 1) Successful CONNECT must clear the handshake timeout on the underlying socket before TLS handoff.
  const tlsSock = await new Promise((resolve, reject) => {{
    openProxiedTlsSocket(proxy, "good.example", 443, 80, (err, sock) => (err ? reject(err) : resolve(sock)));
  }});
  tlsSock.on("error", () => {{}});
  const rawSock = tlsSock._parent;
  assert.ok(rawSock, "expected underlying TCP socket");
  assert.equal(rawSock.timeout, 0, "CONNECT handshake timeout must be cleared on tunnel socket");
  let rawTimedOut = 0;
  let tlsTimedOut = 0;
  rawSock.on("timeout", () => {{ rawTimedOut += 1; }});
  tlsSock.on("timeout", () => {{ tlsTimedOut += 1; }});
  await new Promise((resolve) => setTimeout(resolve, 240));
  assert.equal(rawTimedOut, 0, "underlying tunnel socket must not fire stale CONNECT timeout");
  assert.equal(tlsTimedOut, 0, "TLS socket must not inherit stale CONNECT timeout");
  assert.equal(rawSock.destroyed, false, "tunnel socket must remain open past CONNECT timeoutMs");
  assert.equal(tlsSock.destroyed, false, "TLS socket must remain open past CONNECT timeoutMs");
  tlsSock.destroy();

  // 2) Stalled CONNECT handshake still times out within timeoutMs.
  await assert.rejects(
    () => new Promise((resolve, reject) => {{
      openProxiedTlsSocket(proxy, "hang.example", 443, 80, (err, sock) => (err ? reject(err) : resolve(sock)));
    }}),
    /timed out/,
  );

  // 3) Non-200 CONNECT response fails cleanly with status code.
  await assert.rejects(
    () => new Promise((resolve, reject) => {{
      openProxiedTlsSocket(proxy, "deny.example", 443, 500, (err, sock) => (err ? reject(err) : resolve(sock)));
    }}),
    /HTTP 407/,
  );

  console.log("PROXIED_TLS_TIMEOUT_OK");
}} finally {{
  for (const s of openTunnels) s.destroy();
  await new Promise((resolve) => proxyServer.close(resolve));
}}
"""
        done = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("PROXIED_TLS_TIMEOUT_OK", done.stdout)

    def test_forward_https_through_connect_proxy_end_to_end(self) -> None:
        node = shutil.which("node")
        openssl = shutil.which("openssl")
        if not node or not openssl:
            self.skipTest("node and openssl are required")
        index_js = plugin_dir() / "lib" / "index.js"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            key_path = tmp_dir / "key.pem"
            cert_path = tmp_dir / "cert.pem"
            cfg_path = tmp_dir / "openssl.cnf"
            cfg_path.write_text(
                "[req]\n"
                "distinguished_name = dn\n"
                "x509_extensions = v3_req\n"
                "prompt = no\n"
                "[dn]\n"
                "CN = remote.test\n"
                "[v3_req]\n"
                "subjectAltName = DNS:remote.test,DNS:hang.test,DNS:abort.test,IP:127.0.0.1\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", str(key_path), "-out", str(cert_path), "-days", "1",
                    "-config", str(cfg_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            script = f"""
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import {{ apply, API }} from {json.dumps(index_js.as_uri())};

const key = fs.readFileSync({json.dumps(str(key_path))});
const cert = fs.readFileSync({json.dumps(str(cert_path))});

const tlsServer = https.createServer({{ key, cert }}, (req, res) => {{
  assert.equal(req.headers.authorization, "Bearer secret-remote-tok");
  if (req.url === "/base/api/slow") {{
    // Delay 3x longer than connect_timeout_ms (80ms) to verify handshake timeout is cleared through forward().
    setTimeout(() => {{
      res.writeHead(200, {{ "content-type": "application/json" }});
      res.end(JSON.stringify({{ ok: true, slow: true }}));
    }}, 240);
    return;
  }}
  if (req.url === "/base/api/events") {{
    res.writeHead(200, {{ "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache" }});
    res.write("event: sync\\ndata: {{\\"seq\\":1}}\\n\\n");
    setTimeout(() => {{
      res.write("event: update\\ndata: {{\\"seq\\":2}}\\n\\n");
      res.end();
    }}, 200);
    return;
  }}
  res.writeHead(404);
  res.end();
}});
await new Promise((r) => tlsServer.listen(0, "127.0.0.1", r));
const tlsPort = tlsServer.address().port;

const proxySockets = [];
const connectRequests = [];
let resolveAbortClosed;
const abortClosedOnProxy = new Promise((r) => {{ resolveAbortClosed = r; }});
const proxyServer = http.createServer();
proxyServer.on("connect", (req, clientSock, head) => {{
  proxySockets.push(clientSock);
  connectRequests.push({{ url: req.url, auth: req.headers["proxy-authorization"] }});
  if (req.url.startsWith("hang.test:")) {{
    return; // intentionally stall CONNECT handshake
  }}
  if (req.url.startsWith("abort.test:")) {{
    clientSock.resume();
    clientSock.once("end", () => clientSock.destroy());
    clientSock.once("close", () => resolveAbortClosed(true));
    return; // wait for client disconnect to abort CONNECT
  }}
  const up = net.connect(tlsPort, "127.0.0.1", () => {{
    proxySockets.push(up);
    clientSock.write("HTTP/1.1 200 Connection Established\\r\\n\\r\\n");
    if (head && head.length) up.write(head);
    up.pipe(clientSock);
    clientSock.pipe(up);
  }});
  up.on("error", () => clientSock.destroy());
  clientSock.on("error", () => up.destroy());
}});
await new Promise((r) => proxyServer.listen(0, "127.0.0.1", r));
const proxyPort = proxyServer.address().port;

async function startPlugin(remoteHost, connectTimeoutMs) {{
  let handler = null;
  const cleanups = [];
  const ctx = {{
    get: (k) => (k === "connection" ? {{ requestRejection: () => undefined }} : null),
    effect: (fn) => {{ const stop = fn(); if (typeof stop === "function") cleanups.push(stop); }},
    webServer: {{ register: ({{ handler: h }}) => {{ handler = h; }} }},
  }};
  apply(ctx, {{
    remote_url: `https://${{remoteHost}}:${{tlsPort}}/base`,
    remote_token: "secret-remote-tok",
    remote_proxy: `http://alice:pw@127.0.0.1:${{proxyPort}}`,
    connect_timeout_ms: connectTimeoutMs,
  }});
  const srv = http.createServer((req, res) => handler(req, res));
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  return {{
    port: srv.address().port,
    close: async () => {{
      for (const fn of cleanups) fn();
      await new Promise((r) => srv.close(r));
    }},
  }};
}}

function httpGet(port, path) {{
  return new Promise((resolve, reject) => {{
    const req = http.get({{ host: "127.0.0.1", port, path }}, (res) => {{
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (chunk) => {{ body += chunk; }});
      res.on("end", () => resolve({{ status: res.statusCode, headers: res.headers, body }}));
    }});
    req.on("error", reject);
  }});
}}

const mainPlugin = await startPlugin("remote.test", 80);
const hangPlugin = await startPlugin("hang.test", 80);
const abortPlugin = await startPlugin("abort.test", 5000);
try {{
  // 1) Slow HTTPS JSON response (> 3x connect_timeout_ms) MUST route through CONNECT proxy and succeed.
  const slow = await httpGet(mainPlugin.port, `${{API}}/slow`);
  assert.equal(slow.status, 200, `expected 200 for slow proxied HTTPS, got ${{slow.status}}: ${{slow.body}}`);
  assert.deepEqual(JSON.parse(slow.body), {{ ok: true, slow: true }});
  assert.equal(connectRequests.length, 1, "forward() MUST invoke CONNECT proxy (not bypass it)");
  assert.equal(connectRequests[0].url, `remote.test:${{tlsPort}}`);
  assert.equal(connectRequests[0].auth, `Basic ${{Buffer.from("alice:pw").toString("base64")}}`);

  // 2) Proxied HTTPS SSE stream stays open past connect_timeout_ms and delivers both frames.
  const sse = await httpGet(mainPlugin.port, `${{API}}/events`);
  assert.equal(sse.status, 200);
  assert.ok(sse.body.includes("event: sync"), sse.body);
  assert.ok(sse.body.includes("event: update"), sse.body);
  assert.equal(connectRequests.length, 2);

  // 3) Stalled CONNECT proxy still times out at connect_timeout_ms with HTTP 502.
  const hung = await httpGet(hangPlugin.port, `${{API}}/slow`);
  assert.equal(hung.status, 502);
  assert.ok(hung.body.includes("timed out"), hung.body);

  // 4) Client aborting mid-CONNECT immediately cancels the pending proxy CONNECT socket.
  const abortReq = http.get({{ host: "127.0.0.1", port: abortPlugin.port, path: `${{API}}/slow` }});
  abortReq.on("error", () => {{}});
  await new Promise((r) => setTimeout(r, 40));
  abortReq.destroy();
  const closedQuickly = await Promise.race([
    abortClosedOnProxy,
    new Promise((r) => setTimeout(() => r(false), 1000)),
  ]);
  assert.equal(closedQuickly, true, "client disconnect mid-CONNECT must immediately close proxy CONNECT socket");

  console.log("FORWARD_PROXIED_HTTPS_E2E_OK");
}} finally {{
  await mainPlugin.close();
  await hangPlugin.close();
  await abortPlugin.close();
  for (const s of proxySockets) s.destroy();
  await new Promise((r) => tlsServer.close(r));
  await new Promise((r) => proxyServer.close(r));
}}
"""
            env = {**os.environ, "NODE_EXTRA_CA_CERTS": str(cert_path)}
            done = subprocess.run(
                [node, "--input-type=module", "-e", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("FORWARD_PROXIED_HTTPS_E2E_OK", done.stdout)


if __name__ == "__main__":
    unittest.main()
