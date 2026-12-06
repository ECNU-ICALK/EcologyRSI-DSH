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


if __name__ == "__main__":
    unittest.main()
