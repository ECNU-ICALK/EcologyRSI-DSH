"""The DSH plugin (``plugin/``) and its installer.

``ecogym dsh install`` makes ecogym part of a DSH profile (``web`` by default):

* ``dsh plugin --profile web add link:<plugin>`` puts ``@ecogym/dsh-plugin`` in the profile. The package
  declares a profile layer (``plugin/cordis.patch.yml``), so DSH loads it from then on; the link points at
  this directory, so updating ecogym needs no reinstall (restart DSH to load a new version).
* ``~/.ecogym/dsh-plugin.json`` (``$ECOGYM_DSH_SETTINGS``) records how the plugin starts the service: this
  Python, ECOGYM_HOME and the ecogym variables of the installing shell (data root, agent runtime, dsh).

DSH then starts ``python -m ecogym serve`` with the web app and stops it on exit (running evolutions end
as stopped and can be resumed), and its sidebar gets a 生态进化 panel.
``ecogym dsh uninstall`` takes the plugin out again, and the settings file unless another profile's
install wrote it.

``ecogym dsh autostart on`` (macOS) makes launchd start ``dsh --profile web --no-open`` at login and again
after a crash or a kill, independent of any terminal or editor: a DSH started from an agent's shell ended
with the agent's turn (2026-11-04), and a restart of the machine ended everything. Its output, with the
web address and token, goes to ``~/.ecogym/dsh-web.log``; ``status`` prints the latest address and ``off``
stops it and removes the job. The job file and the log are private (0600): the job may carry proxy settings,
the log holds each start's token. Model keys are not copied into the job; a key that only this shell's
environment holds is reported, since the DSH launchd starts cannot see it.
"""

from __future__ import annotations

import contextlib
import json
import os
import plistlib
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PACKAGE = "@ecogym/dsh-plugin"
CARRIED = ("ECOGYM_DATA_ROOT", "ECOGYM_RUNTIME_PYTHON", "ECOGYM_DSH_BIN", "ECOGYM_CACHE_DIR")
LAUNCH_PATH = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")
LAUNCH_CARRIED = ("LANG", "DSH_HOME", "ECOGYM_DSH_SETTINGS", "ECOGYM_CREDENTIALS_FILE", "ECOGYM_UPSTREAM_PROXY",
                  "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "all_proxy",
                  "no_proxy")
LOG_TAIL = 65_536  # bytes of the log read for the latest address


def plugin_dir() -> Path:
    return Path(__file__).resolve().parent / "plugin"


def settings_path() -> Path:
    configured = os.environ.get("ECOGYM_DSH_SETTINGS")
    return Path(configured).expanduser() if configured else Path.home() / ".ecogym" / "dsh-plugin.json"


def profile_dir(profile: str) -> Path:
    home = Path(os.environ.get("DSH_HOME") or Path.home() / ".dsh").expanduser()
    return home / "profiles" / profile


def find_dsh() -> str:
    found = os.environ.get("ECOGYM_DSH_BIN") or shutil.which("dsh")
    if not found:
        raise FileNotFoundError("dsh not found: install DeepSeek Harness (npm install --global @deepseek-ai/dsh)")
    return found


def _dsh(dsh: str, *args: str) -> str:
    try:
        done = subprocess.run([dsh, *args], capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"dsh {' '.join(args)} did not finish in 15 minutes") from None
    if done.returncode != 0:
        raise RuntimeError(f"dsh {' '.join(args)} failed:\n{(done.stdout + done.stderr)[-3000:]}")
    return done.stdout + done.stderr


def _manifest(profile: Path) -> dict[str, Any]:
    try:
        return json.loads((profile / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def install(*, profile: str = "web", home: Path | None = None, ledger: Path | None = None,
            env: dict[str, str] | None = None) -> dict[str, Any]:
    dsh = find_dsh()
    plugin = plugin_dir()
    if not (plugin / "package.json").is_file():
        raise FileNotFoundError(f"the plugin files are missing from {plugin}")
    _dsh(dsh, "plugin", "--profile", profile, "add", f"link:{plugin}")
    directory = profile_dir(profile)
    bundles = ((_manifest(directory).get("dsh") or {}).get("profile") or {}).get("bundles") or []
    if PACKAGE not in bundles:
        raise RuntimeError(f"dsh added {PACKAGE} to {directory} but not as a profile layer; this DSH may be "
                           "too old for plugin layers (dsh.bundle)")
    notes = []
    path = settings_path()
    try:
        previous = json.loads(path.read_text(encoding="utf-8")).get("profile")
    except (OSError, ValueError, AttributeError):
        previous = None
    if previous and previous != profile:  # one settings file serves every profile with the plugin
        notes.append(f"{path} was written for profile {previous}; every profile with the plugin "
                     f"({previous} included) now uses these settings")
    carried = {key: os.environ[key] for key in CARRIED if os.environ.get(key)}
    carried.setdefault("ECOGYM_DSH_BIN", str(Path(dsh).absolute()))
    home = Path(home or os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym").expanduser().absolute()
    settings = {"python": sys.executable, "home": str(home), "env": {**carried, **(env or {})},
                "profile": profile, "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if ledger is not None:
        settings["ledger"] = str(Path(ledger).expanduser().absolute())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {**settings, "profile_dir": str(directory), "plugin": str(plugin), "settings": str(path),
            "notes": notes}


def uninstall(*, profile: str = "web") -> dict[str, Any]:
    """Take the plugin out of ``profile``; the settings file goes too unless it was written for another one."""

    dsh = find_dsh()
    directory = profile_dir(profile)
    removed = PACKAGE in (_manifest(directory).get("dependencies") or {})
    if removed:
        _dsh(dsh, "plugin", "--profile", profile, "remove", PACKAGE)
    path = settings_path()
    try:
        owner = json.loads(path.read_text(encoding="utf-8")).get("profile")
    except (OSError, ValueError, AttributeError):
        owner = None
    deleted = path.is_file() and owner in (None, profile)
    if deleted:
        path.unlink()
    return {"profile": str(directory), "removed": removed, "settings_removed": str(path) if deleted else None,
            "settings_kept_for": owner if path.is_file() else None}


def configure_remote(*, url: str | None = None, token: str | None = None, proxy: str | None = None) -> dict[str, Any]:
    """Point the DSH plugin at a remote ``ecogym serve`` URL (or clear remote mode when ``url`` is None)."""

    from urllib.parse import urlparse

    path = settings_path()
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            settings = {}
    except (OSError, ValueError):
        settings = {}
    if url is None:
        settings.pop("remote_url", None)
        settings.pop("remote_token", None)
        settings.pop("remote_proxy", None)
    else:
        cleaned = url.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"remote URL must be http:// or https:// with a hostname, got {url!r}")
        settings["remote_url"] = cleaned
        if token is not None:
            if token.strip():
                settings["remote_token"] = token.strip()
            else:
                settings.pop("remote_token", None)
        if proxy is not None:
            if proxy.strip():
                settings["remote_proxy"] = proxy.strip()
            else:
                settings.pop("remote_proxy", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings, ensure_ascii=False, indent=1) + "\n"
    if settings.get("remote_token"):
        tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
    else:
        path.write_text(payload, encoding="utf-8")
    return {
        "mode": "remote" if settings.get("remote_url") else "local",
        "remote_url": settings.get("remote_url"),
        "remote_token_configured": bool(settings.get("remote_token")),
        "remote_proxy": settings.get("remote_proxy"),
        "settings": str(path),
    }


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def status(*, profile: str = "web") -> dict[str, Any]:
    directory = profile_dir(profile)
    manifest = _manifest(directory)
    path = settings_path()
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        settings = loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        settings = None
    raw_env = settings.get("env") if settings else None
    env = raw_env if isinstance(raw_env, dict) else {}
    raw_home = settings.get("home") if settings else None
    home = Path(
        raw_home
        if isinstance(raw_home, str) and raw_home.strip()
        else (os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym")
    ).expanduser()
    raw_runtime = env.get("ECOGYM_RUNTIME_PYTHON") or os.environ.get("ECOGYM_RUNTIME_PYTHON")
    runtime = Path(
        raw_runtime
        if isinstance(raw_runtime, str) and raw_runtime.strip()
        else home / "runtime" / "python" / "bin" / "python"
    ).expanduser()
    remote_url = (settings or {}).get("remote_url") or os.environ.get("ECOGYM_REMOTE_URL") or None
    py = settings.get("python") if settings else None
    python_found = isinstance(py, str) and bool(py.strip()) and _safe_is_file(Path(py))
    return {
        "mode": "remote" if remote_url else "local",
        "remote_url": remote_url,
        "remote_token_configured": bool((settings or {}).get("remote_token") or os.environ.get("ECOGYM_REMOTE_TOKEN")),
        "dsh": os.environ.get("ECOGYM_DSH_BIN") or shutil.which("dsh"),
        "profile": str(directory),
        "installed": PACKAGE in (manifest.get("dependencies") or {}),
        "layer": PACKAGE in (((manifest.get("dsh") or {}).get("profile") or {}).get("bundles") or []),
        "settings": str(path) if settings is not None else None,
        "python": py,
        "python_found": python_found,
        "home": str(home),
        "agent_runtime": str(runtime),
        "agent_runtime_found": _safe_exists(runtime),
        "data_root": env.get("ECOGYM_DATA_ROOT"),
    }


def launch_agent(profile: str = "web") -> tuple[str, Path]:
    """The launchd label and job file that start ``profile``."""

    label = f"local.ecogym.dsh.{profile}"
    return label, Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"


def autostart_log(profile: str = "web") -> Path:
    return Path.home() / ".ecogym" / f"dsh-{profile}.log"


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)


def _others(profile: str) -> list[int]:
    """Processes serving ``profile`` that this job did not start (they hold its port)."""

    names = f"(--profile {re.escape(profile)}|{re.escape(profile)})" if profile == "web" else \
        f"--profile {re.escape(profile)}"
    found = subprocess.run(["pgrep", "-f", f"/dsh {names}( |$)"], capture_output=True, text=True).stdout.split()
    return [int(pid) for pid in found if pid.isdigit()]


def _shell_only_keys() -> list[str]:
    """API keys of the model routes that only this shell's environment holds (no credential file has them)."""

    from ..episodes import providers
    from ..kernel.secrets import in_files

    try:
        names = {route.key_env for route in providers.routes().values() if route.key_env}
    except (providers.ModelError, OSError):
        return []
    return sorted(name for name in names if os.environ.get(name, "").strip() and not in_files(name))


def autostart(*, profile: str = "web", enable: bool) -> dict[str, Any]:
    """Start ``dsh --profile <profile> --no-open`` at login and after a crash (``enable``), or stop it and remove the
    job. Enabling again rewrites the job and restarts DSH with it."""

    if sys.platform != "darwin":
        raise RuntimeError("autostart uses launchd, so it works on macOS only")
    label, plist = launch_agent(profile)
    target = f"gui/{os.getuid()}/{label}"
    loaded = _launchctl("print", target).returncode == 0
    if not enable:
        if loaded:
            _launchctl("bootout", target)  # stops the DSH it started
        removed = plist.is_file()
        if removed:
            plist.unlink()
        return {"label": label, "plist": str(plist), "stopped": loaded, "removed": removed}
    dsh = str(Path(find_dsh()).absolute())
    if "--no-open" not in _dsh(dsh, "--profile", profile, "--help"):
        raise RuntimeError(f"profile {profile} does not serve the web UI (dsh --profile {profile} --help lists no "
                           "--no-open)")
    node = shutil.which("node")
    path = ":".join(dict.fromkeys([str(Path(dsh).parent), *([str(Path(node).parent)] if node else []),
                                   str(Path.home() / ".local" / "bin"), *LAUNCH_PATH]))
    env = {"PATH": path, "LANG": os.environ.get("LANG") or "en_US.UTF-8"}
    env.update({key: os.environ[key] for key in LAUNCH_CARRIED if os.environ.get(key) and key not in env})
    log = autostart_log(profile)
    log.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": label,
        "ProgramArguments": [dsh, "--profile", profile, "--no-open"],
        "EnvironmentVariables": env,
        "WorkingDirectory": str(Path.home()),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # again after a crash or a kill; not after DSH quits by itself
        "ThrottleInterval": 30,
        "AbandonProcessGroup": True,  # the ecogym service finishes its own shutdown: runs end as stopped
        "ExitTimeOut": 45,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    if loaded:
        _launchctl("bootout", target)
        for _ in range(30):  # bootout returns before the job is gone
            if _launchctl("print", target).returncode != 0:
                break
            time.sleep(1)
    notes = []
    others = _others(profile)
    if others:
        notes.append(f"another DSH serves profile {profile} (pid {', '.join(map(str, others))}); the started one "
                     "cannot take its port until it stops, and launchd tries again every 30 seconds")
    shell_only = _shell_only_keys()
    if shell_only:
        notes.append(f"{', '.join(shell_only)} is set only in this shell's environment, which the DSH launchd starts "
                     "does not see; store it in DSH's credential store (~/.dsh/.credentials.yaml) or in "
                     "$ECOGYM_CREDENTIALS_FILE, or runs that need it will fail")
    plist.parent.mkdir(parents=True, exist_ok=True)
    # private: the job may carry proxy settings, and the log gets each start's web address with its token
    with os.fdopen(os.open(plist, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
        plistlib.dump(job, handle)
    os.chmod(plist, 0o600)
    with os.fdopen(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as handle:
        handle.write(f"---- {time.strftime('%Y-%m-%d %H:%M:%S')} launchd job {label} (re)loaded\n")
    os.chmod(log, 0o600)
    done = _launchctl("bootstrap", f"gui/{os.getuid()}", str(plist))
    if done.returncode != 0:
        raise RuntimeError(f"launchctl bootstrap {plist} failed: {(done.stdout + done.stderr).strip()[:500]}")
    return {"label": label, "plist": str(plist), "log": str(log), "program": job["ProgramArguments"], "path": path,
            "notes": notes}


def autostart_status(*, profile: str = "web", since: int = 0) -> dict[str, Any]:
    """The launchd job of ``profile`` and the latest web address in its log (written after byte ``since``)."""

    label, plist = launch_agent(profile)
    log = autostart_log(profile)
    found: dict[str, Any] = {"label": label, "plist": str(plist) if plist.is_file() else None, "loaded": False,
                             "state": None, "pid": None, "last_exit": None, "log": str(log), "url": None,
                             "service": None}
    if sys.platform == "darwin":
        done = _launchctl("print", f"gui/{os.getuid()}/{label}")
        if done.returncode == 0:
            found["loaded"] = True
            for key, pattern in (("state", r"^\s*state = (.+)$"), ("pid", r"^\s*pid = (\d+)$"),
                                 ("last_exit", r"^\s*last exit code = (.+)$")):
                match = re.search(pattern, done.stdout, re.MULTILINE)
                if match:
                    found[key] = int(match.group(1)) if key == "pid" else match.group(1).strip()
    if log.is_file():
        size = log.stat().st_size
        with log.open("rb") as handle:
            handle.seek(max(since, size - LOG_TAIL, 0))
            lines = handle.read().decode("utf-8", "replace").splitlines()
        urls = [line.split("dsh web: ", 1)[1].strip() for line in lines if line.startswith("dsh web: http")]
        ready = [line.strip() for line in lines if "service ready" in line]
        found["url"] = urls[-1] if urls else None
        found["service"] = ready[-1] if ready else None
        found["log_bytes"] = size
    return found


__all__ = ["PACKAGE", "autostart", "autostart_log", "autostart_status", "configure_remote", "install",
           "launch_agent", "plugin_dir", "profile_dir", "settings_path", "status", "uninstall"]
