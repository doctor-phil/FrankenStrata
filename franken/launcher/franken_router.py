#!/usr/bin/env python3
"""franken_router.py — Cross-OS concurrent mixed-vendor multi-model supervisor & HTTP router.

Implements `strata franken serve-multi --config <franken-models.json> [--host 127.0.0.1] [--port 8080]`:
  - Supervises N independent child `terminal/serve/server.py` (or custom) servers on
    internal loopback ports, each targeting its own GPU vendor/engine (e.g. AMD HIP +
    Intel SYCL simultaneously, or a pooled multi-GPU FrankenStrata launch).
  - Serves a unified OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`)
    and Anthropic (`/v1/messages`) endpoint over a multi-threaded `ThreadingHTTPServer`
    so requests to disjoint GPUs execute concurrently in parallel with zero-buffering
    SSE streaming pass-through and client-disconnect propagation.
  - Enforces GPU-ownership conflict resolution: disjoint GPU models remain resident
    concurrently; loading or requesting a model whose `gpus` overlap an active model
    cleanly drains and unloads conflicting model(s) before starting the requested one.
  - Serves a self-contained HTML/JS status & model-control dashboard at `GET /` with
    one-click Load / Unload buttons (`POST /v1/models/{id}/load`, `/unload`), live
    status (`GET /health`, `GET /v1/status`), and reverse-proxy links (`/proxy/{id}/`)
    to each loaded model's Strata web chat UI.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from franken.launcher.franken_launch import (
    _is_windows,
    _resolve_server_python,
    cleanup_shm_paths,
)
from franken.launcher.ram_governor import (
    DEFAULT_RAM_LIMIT_PCT,
    RamGovernor,
    clamp_ram_limit_pct,
    compute_pool_budgets,
    linux_cgroup_prefix,
    system_memory_info,
    terminate_windows_tree,
)


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _normalize_gpu_id(raw: str) -> str:
    return str(raw).strip().lower()


def _gpu_env_overrides(gpus: Sequence[str]) -> dict[str, str]:
    """Derives vendor-specific device isolation env vars from model `gpus` entries like ['hip:0']."""
    by_vendor: dict[str, list[str]] = {}
    for raw in gpus:
        g = _normalize_gpu_id(raw)
        if ":" in g:
            v, idx = g.split(":", 1)
            by_vendor.setdefault(v, []).append(idx)
    env: dict[str, str] = {}
    if "cuda" in by_vendor and len(by_vendor) == 1:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(by_vendor["cuda"])
    if "hip" in by_vendor and len(by_vendor) == 1:
        env["HIP_VISIBLE_DEVICES"] = ",".join(by_vendor["hip"])
        env["ROCR_VISIBLE_DEVICES"] = ",".join(by_vendor["hip"])
    if "sycl" in by_vendor and len(by_vendor) == 1:
        env["ONEAPI_DEVICE_SELECTOR"] = ";".join(f"level_zero:{i}" for i in by_vendor["sycl"])
    return env


@dataclass
class ModelEntry:
    id: str
    gpus: list[str] = field(default_factory=list)
    name: str = ""
    backend: str = ""
    exe: str = ""
    args: list[str] = field(default_factory=list)
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    tokenizer: str = ""
    config_path: str = ""          # optional pre-existing Strata serve config JSON
    command: list[str] = field(default_factory=list)  # optional custom child server argv ({port} placeholder)
    preload: bool = False
    startup_timeout_s: float = 180.0
    health_path: str = "/health"
    shm_names: list[str] = field(default_factory=list)
    extra_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelEntry":
        mid = str(d.get("id") or d.get("model_name") or "").strip()
        if not mid:
            raise ValueError("each model entry requires a non-empty 'id'")
        gpus = [_normalize_gpu_id(g) for g in (d.get("gpus") or []) if str(g).strip()]
        return cls(
            id=mid,
            gpus=gpus,
            name=str(d.get("name") or mid),
            backend=str(d.get("backend") or (gpus[0].split(":")[0] if gpus and ":" in gpus[0] else "")),
            exe=str(d.get("exe") or ""),
            args=[str(a) for a in (d.get("args") or [])],
            cwd=str(d.get("cwd") or ""),
            env={str(k): str(v) for k, v in (d.get("env") or {}).items()},
            tokenizer=str(d.get("tokenizer") or ""),
            config_path=str(d.get("config") or d.get("config_path") or ""),
            command=[str(c) for c in (d.get("command") or [])],
            preload=bool(d.get("preload", False)),
            startup_timeout_s=float(d.get("startup_timeout_s", 180.0)),
            health_path=str(d.get("health_path") or "/health"),
            shm_names=[str(s) for s in (d.get("shm_names") or [])],
            extra_config={
                k: v for k, v in d.items()
                if k not in {
                    "id", "name", "gpus", "backend", "exe", "args", "cwd", "env",
                    "tokenizer", "config", "config_path", "command", "preload",
                    "startup_timeout_s", "health_path", "shm_names",
                }
            },
        )


@dataclass
class _ManagedChild:
    entry: ModelEntry
    state: str = "unloaded"   # unloaded | loading | loaded | unloading | error
    port: int = 0
    proc: subprocess.Popen | None = None
    temp_config: Path | None = None
    in_flight: int = 0
    requests_served: int = 0
    last_error: str = ""
    loaded_at: float = 0.0
    drained_cond: threading.Condition = field(default_factory=threading.Condition)


class MultiModelSupervisor:
    """Supervises N model servers with concurrent disjoint-GPU serving & conflict swapping."""

    def __init__(
        self,
        entries: Sequence[ModelEntry],
        *,
        repo_root: Path = REPO_ROOT,
        swap_timeout_s: float = 30.0,
        server_python: str | None = None,
        internal_host: str = "127.0.0.1",
        api_key: str | None = None,
        ram_limit_pct: int | None = None,
        ram_trim_enabled: bool = True,
        ram_hard_cap: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.swap_timeout_s = float(swap_timeout_s)
        self.server_python = server_python
        self.internal_host = internal_host
        self.api_key = api_key
        self._explicit_ram_limit = ram_limit_pct is not None
        self.ram_limit_pct = clamp_ram_limit_pct(ram_limit_pct) if ram_limit_pct is not None else DEFAULT_RAM_LIMIT_PCT
        self.ram_trim_enabled = bool(ram_trim_enabled)
        self.ram_hard_cap = bool(ram_hard_cap)
        self._lock = threading.RLock()
        self._children: dict[str, _ManagedChild] = {}
        self._order: list[str] = []
        self._ram_stop_reason = ""
        for e in entries:
            if e.id in self._children:
                raise ValueError(f"duplicate model id: {e.id}")
            self._children[e.id] = _ManagedChild(entry=e)
            self._order.append(e.id)
        self.ram_governor = RamGovernor(
            self._active_root_pids,
            limit_pct=self.ram_limit_pct,
            trim_enabled=self.ram_trim_enabled,
            hard_cap_enabled=self.ram_hard_cap,
            on_limit_exceeded=self._stop_for_ram_budget if self._explicit_ram_limit else None,
        )
        self.ram_governor.start()

    def _active_root_pids(self) -> list[int]:
        with self._lock:
            return [
                c.proc.pid
                for c in self._children.values()
                if c.proc is not None and c.proc.poll() is None and c.state in ("loaded", "loading")
            ]

    def _stop_for_ram_budget(self, reason: str) -> None:
        print(reason, file=sys.stderr, flush=True)
        with self._lock:
            self._ram_stop_reason = reason
            for child in self._children.values():
                if child.proc is not None:
                    self._cleanup_child(child)
                    child.state = "error"
                    child.last_error = reason
                    child.loaded_at = 0.0

    def model_ids(self) -> list[str]:
        return list(self._order)

    def has_model(self, model_id: str) -> bool:
        return model_id in self._children

    def _gpus_overlap(self, a: Sequence[str], b: Sequence[str]) -> bool:
        if not a or not b:
            return False
        return bool(set(a) & set(b))

    def _build_child_command(self, entry: ModelEntry, port: int) -> tuple[list[str], dict[str, str], Path | None]:
        env = dict(os.environ)
        env.update(_gpu_env_overrides(entry.gpus))
        env.update(entry.env)

        if self._explicit_ram_limit and "STRATA_RAM_KEEP_GIB" not in env:
            mem = system_memory_info()
            if mem["total_bytes"] > 0:
                budget = compute_pool_budgets(
                    mem["total_bytes"],
                    self.ram_governor.limit_pct,
                    num_simultaneous_pools=max(1, len(self._order)),
                    unified_memory=mem["unified_memory"],
                )
                env["STRATA_RAM_KEEP_GIB"] = str(budget.os_keep_gib)

        if entry.command:
            cmd = [c.replace("{port}", str(port)).replace("{host}", self.internal_host) for c in entry.command]
            return cmd, env, None

        temp_cfg: Path | None = None
        if entry.config_path:
            cfg_path = Path(entry.config_path)
        else:
            if not entry.exe:
                raise ValueError(f"model '{entry.id}' requires either 'command', 'config', or 'exe'")
            cfg_obj: dict[str, Any] = {
                "exe": entry.exe,
                "args": list(entry.args),
                "cwd": entry.cwd or str(self.repo_root),
                "model_name": entry.id,
                "backend": entry.backend or "hip",
                "host": self.internal_host,
                **entry.extra_config,
            }
            if entry.tokenizer:
                cfg_obj["tokenizer"] = entry.tokenizer
            fd, raw = tempfile.mkstemp(prefix=f"franken-multi-{entry.id}-", suffix=".json")
            os.close(fd)
            temp_cfg = Path(raw)
            temp_cfg.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            cfg_path = temp_cfg

        py = self.server_python or _resolve_server_python(self.repo_root)
        srv = self.repo_root / "terminal" / "serve" / "server.py"
        cmd = [
            py, str(srv),
            "--engine", "strata",
            "--config", str(cfg_path),
            "--host", self.internal_host,
            "--port", str(port),
            "--no-api-key",
        ]
        if self._explicit_ram_limit and self.ram_hard_cap and sys.platform.startswith("linux"):
            mem = system_memory_info()
            if mem["total_bytes"] > 0:
                budget = compute_pool_budgets(
                    mem["total_bytes"],
                    self.ram_governor.limit_pct,
                    num_simultaneous_pools=max(1, len(self._order)),
                )
                prefix = linux_cgroup_prefix(int(budget.per_pool_ram_gib * (1024 ** 3)))
                if prefix:
                    cmd = [*prefix, *cmd]
        return cmd, env, temp_cfg

    def _spawn_process(self, cmd: list[str], env: dict[str, str], cwd: str) -> subprocess.Popen:
        kw: dict[str, Any] = {
            "env": env,
            "cwd": cwd or str(self.repo_root),
            "stdout": subprocess.DEVNULL,
            "stderr": sys.stderr,
        }
        if _is_windows():
            kw["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            kw["start_new_session"] = True
        return subprocess.Popen(cmd, **kw)

    def _terminate_process(self, proc: subprocess.Popen | None, grace_s: float = 3.0) -> None:
        if proc is None or proc.poll() is not None:
            return
        if _is_windows() or not hasattr(os, "killpg"):
            if _is_windows():
                try:
                    terminate_windows_tree(proc.pid)
                except OSError:
                    pass
            try:
                proc.terminate()
            except OSError:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            if _is_windows() or not hasattr(os, "killpg"):
                try:
                    proc.kill()
                except OSError:
                    pass
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def _probe_health(self, port: int, health_path: str) -> bool:
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.internal_host, port, timeout=1.5)
            conn.request("GET", health_path)
            resp = conn.getresponse()
            resp.read()
            return 200 <= resp.status < 300
        except OSError:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def _cleanup_child(self, child: _ManagedChild) -> None:
        proc = child.proc
        child.proc = None
        child.port = 0
        self._terminate_process(proc)
        if child.temp_config is not None:
            try:
                child.temp_config.unlink(missing_ok=True)
            except OSError:
                pass
            child.temp_config = None
        if child.entry.shm_names:
            cleanup_shm_paths(child.entry.shm_names)

    def unload_model(self, model_id: str, timeout_s: float | None = None) -> tuple[bool, str]:
        with self._lock:
            child = self._children.get(model_id)
            if child is None:
                return False, f"unknown model '{model_id}'"
            if child.state == "unloaded":
                return True, "already unloaded"
            child.state = "unloading"

        wait_s = self.swap_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + wait_s
        with child.drained_cond:
            while child.in_flight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                child.drained_cond.wait(timeout=rem)

        with self._lock:
            self._cleanup_child(child)
            child.state = "unloaded"
            child.loaded_at = 0.0
            child.last_error = ""
        return True, "unloaded"

    def load_model(self, model_id: str) -> tuple[bool, str]:
        with self._lock:
            child = self._children.get(model_id)
            if child is None:
                return False, f"unknown model '{model_id}'"
            if self._ram_stop_reason:
                return False, self._ram_stop_reason
            if child.state == "loaded" and child.proc is not None and child.proc.poll() is None:
                return True, "already loaded"
            # Identify overlapping-GPU active models to unload before spawning this one.
            conflicts = [
                cid for cid, other in self._children.items()
                if cid != model_id
                and other.state in ("loaded", "loading")
                and self._gpus_overlap(child.entry.gpus, other.entry.gpus)
            ]

        for cid in conflicts:
            self.unload_model(cid)

        with self._lock:
            if self._ram_stop_reason:
                return False, self._ram_stop_reason
            if child.state == "loaded" and child.proc is not None and child.proc.poll() is None:
                return True, "already loaded"
            child.state = "loading"
            child.last_error = ""
            port = _pick_free_port(self.internal_host)
            try:
                cmd, env, temp_cfg = self._build_child_command(child.entry, port)
                proc = self._spawn_process(cmd, env, child.entry.cwd)
            except Exception as exc:
                child.state = "error"
                child.last_error = str(exc)
                return False, child.last_error
            child.port = port
            child.proc = proc
            child.temp_config = temp_cfg

        deadline = time.monotonic() + child.entry.startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if self._probe_health(port, child.entry.health_path):
                ready = True
                break
            time.sleep(0.1)

        with self._lock:
            if self._ram_stop_reason:
                return False, self._ram_stop_reason
            if ready and proc.poll() is None:
                child.state = "loaded"
                child.loaded_at = time.time()
                loaded_pid = proc.pid
            else:
                loaded_pid = None
                rc = proc.poll()
                err = f"child server exited with code {rc}" if rc is not None else "startup health check timed out"
                self._cleanup_child(child)
                child.state = "error"
                child.last_error = err
                return False, err

        # Outside the lock: immediately evict dead already-in-VRAM mapped file pages
        # to OS Standby Cache and apply the configured physical working-set ceiling.
        if loaded_pid is not None:
            try:
                self.ram_governor.on_model_loaded(loaded_pid)
            except Exception:
                pass
        return True, "loaded"

    def acquire_port(self, model_id: str) -> tuple[int | None, str]:
        """Ensures `model_id` is loaded and increments its in_flight refcount."""
        if not self.has_model(model_id):
            return None, f"unknown model '{model_id}'"
        with self._lock:
            child = self._children[model_id]
            if child.state == "loaded" and child.proc is not None and child.proc.poll() is None:
                with child.drained_cond:
                    child.in_flight += 1
                    child.requests_served += 1
                return child.port, ""

        ok, msg = self.load_model(model_id)
        if not ok:
            return None, msg

        with self._lock:
            child = self._children[model_id]
            if child.state != "loaded" or child.port <= 0:
                return None, child.last_error or "model became unavailable"
            with child.drained_cond:
                child.in_flight += 1
                child.requests_served += 1
            return child.port, ""

    def release_port(self, model_id: str) -> None:
        child = self._children.get(model_id)
        if child is None:
            return
        with child.drained_cond:
            if child.in_flight > 0:
                child.in_flight -= 1
            if child.in_flight == 0:
                child.drained_cond.notify_all()

    def preload_all(self) -> None:
        """Concurrently preloads models marked `preload: true` whose GPUs do not conflict."""
        wanted = [cid for cid in self._order if self._children[cid].entry.preload]
        threads: list[threading.Thread] = []
        used_gpus: set[str] = set()
        for cid in wanted:
            gset = set(self._children[cid].entry.gpus)
            if gset & used_gpus:
                continue
            used_gpus |= gset
            t = threading.Thread(target=self.load_model, args=(cid,), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

    def status_snapshot(self) -> dict[str, Any]:
        models: list[dict[str, Any]] = []
        with self._lock:
            for cid in self._order:
                c = self._children[cid]
                alive = c.proc is not None and c.proc.poll() is None
                if c.state == "loaded" and not alive:
                    c.state = "error"
                    c.last_error = f"exited unexpectedly (rc={c.proc.returncode if c.proc else -1})"
                    c.port = 0
                models.append({
                    "id": c.entry.id,
                    "name": c.entry.name,
                    "gpus": list(c.entry.gpus),
                    "backend": c.entry.backend,
                    "state": c.state,
                    "loaded": c.state == "loaded",
                    "busy": c.in_flight > 0,
                    "in_flight": c.in_flight,
                    "requests_served": c.requests_served,
                    "port": c.port if c.state == "loaded" else None,
                    "pid": c.proc.pid if (c.proc is not None and alive) else None,
                    "last_error": c.last_error,
                    "chat_url": f"/proxy/{urllib.parse.quote(c.entry.id, safe='')}/" if c.state == "loaded" else None,
                })
        return {
            "ok": True,
            "router": "frankenstrata-serve-multi",
            "loaded_count": sum(1 for m in models if m["loaded"]),
            "total_count": len(models),
            "models": models,
            "ram_governor": self.ram_governor.snapshot(),
        }

    def models_openai_payload(self) -> dict[str, Any]:
        snap = self.status_snapshot()
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": f"frankenstrata ({m['backend'] or 'mixed'})",
                    "gpus": m["gpus"],
                    "loaded": m["loaded"],
                    "state": m["state"],
                    "busy": m["busy"],
                }
                for m in snap["models"]
            ],
        }

    def shutdown_all(self) -> None:
        self.ram_governor.stop()
        for cid in list(self._order):
            try:
                self.unload_model(cid, timeout_s=2.0)
            except Exception:
                pass


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FrankenStrata Multi-Model Router</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--green:#3fb950;--amber:#d29922;--red:#f85149;--blue:#58a6ff}
*{box-sizing:border-box}
body{margin:0;padding:24px;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
.wrap{max-width:980px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:20px;border-bottom:1px solid var(--border);padding-bottom:12px}
h1{margin:0;font-size:20px}
.sub{color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:10px}
.row{display:flex;justify-content:space-between;align-items:center;gap:8px}
.title{font-weight:600;font-size:15px;word-break:break-all}
.pill{font-size:11px;padding:2px 8px;border-radius:999px;font-weight:600;text-transform:uppercase}
.loaded{background:rgba(63,185,80,.18);color:var(--green)}
.busy{background:rgba(210,153,34,.2);color:var(--amber)}
.loading,.unloading{background:rgba(88,166,255,.18);color:var(--blue)}
.unloaded{background:rgba(139,148,158,.15);color:var(--muted)}
.error{background:rgba(248,81,73,.2);color:var(--red)}
.gpus{display:flex;flex-wrap:wrap;gap:6px}
.gpu{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;background:#0d1117;border:1px solid var(--border);padding:2px 7px;border-radius:6px;color:var(--blue)}
.meta{font-size:12px;color:var(--muted)}
.err{font-size:12px;color:var(--red);word-break:break-word}
.actions{display:flex;gap:8px;margin-top:auto}
button,a.btn{cursor:pointer;font-size:13px;font-weight:500;padding:6px 12px;border-radius:6px;border:1px solid var(--border);background:#21262d;color:var(--fg);text-decoration:none;display:inline-flex;align-items:center}
button:hover,a.btn:hover{border-color:var(--blue)}
button:disabled{opacity:.5;cursor:not-allowed}
.primary{background:#238636;border-color:#2ea043}
.danger{background:#da3633;border-color:#f85149}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>FrankenStrata Multi-Model Router</h1><div class="sub" id="summary">Loading status...</div></div>
    <div class="sub">OpenAI: <code>/v1/chat/completions</code> &middot; Anthropic: <code>/v1/messages</code></div>
  </header>
  <div class="grid" id="grid"></div>
</div>
<script>
async function act(id, verb) {
  await fetch('/v1/models/' + encodeURIComponent(id) + '/' + verb, {method: 'POST'});
  await refresh();
}
function badge(m) {
  if (m.state === 'loaded' && m.busy) return ['busy', 'busy (' + m.in_flight + ')'];
  return [m.state, m.state];
}
async function refresh() {
  try {
    const r = await fetch('/v1/status');
    const data = await r.json();
    document.getElementById('summary').textContent =
      data.loaded_count + ' of ' + data.total_count + ' models loaded';
    const grid = document.getElementById('grid');
    grid.innerHTML = '';
    for (const m of data.models) {
      const [cls, label] = badge(m);
      const card = document.createElement('div');
      card.className = 'card';
      const gpus = (m.gpus.length ? m.gpus : ['cpu']).map(g => '<span class="gpu">' + g + '</span>').join('');
      const chatLink = m.chat_url ? '<a class="btn" href="' + m.chat_url + '" target="_blank">Chat UI</a>' : '';
      const errHtml = m.last_error ? '<div class="err">' + m.last_error + '</div>' : '';
      const busy = m.state === 'loading' || m.state === 'unloading';
      const btn = m.loaded
        ? '<button class="danger" ' + (busy ? 'disabled' : '') + ' onclick="act(' + JSON.stringify(m.id) + ',\\'unload\\')">Unload</button>'
        : '<button class="primary" ' + (busy ? 'disabled' : '') + ' onclick="act(' + JSON.stringify(m.id) + ',\\'load\\')">Load</button>';
      card.innerHTML =
        '<div class="row"><div class="title">' + m.id + '</div><span class="pill ' + cls + '">' + label + '</span></div>' +
        '<div class="gpus">' + gpus + '</div>' +
        '<div class="meta">Requests served: ' + m.requests_served + (m.port ? ' &middot; Port ' + m.port : '') + '</div>' +
        errHtml +
        '<div class="actions">' + btn + chatLink + '</div>';
      grid.appendChild(card);
    }
  } catch (e) {
    document.getElementById('summary').textContent = 'Status error: ' + e;
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})


class FrankenRouterServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], supervisor: MultiModelSupervisor) -> None:
        self.supervisor = supervisor
        super().__init__(addr, FrankenRouterHandler)


class FrankenRouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = self.server.supervisor.api_key  # type: ignore[attr-defined]
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        xkey = self.headers.get("x-api-key", "")
        if auth == f"Bearer {expected}" or xkey == expected:
            return True
        self._send_json(401, {"error": {"message": "unauthorized", "type": "auth_error"}})
        return False

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def _proxy_request(self, model_id: str, upstream_path: str, method: str, body: bytes) -> None:
        sup: MultiModelSupervisor = self.server.supervisor  # type: ignore[attr-defined]
        port, err = sup.acquire_port(model_id)
        if port is None:
            status = 404 if err.startswith("unknown model") else 503
            self._send_json(status, {"error": {"message": err, "type": "router_error"}})
            return

        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(sup.internal_host, port, timeout=600)
            fwd_headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in _HOP_BY_HOP
            }
            if body:
                fwd_headers["Content-Length"] = str(len(body))
            conn.request(method, upstream_path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            ctype = ""
            is_sse = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in _HOP_BY_HOP:
                    continue
                if kl == "content-type":
                    ctype = v.lower()
                    is_sse = "text/event-stream" in ctype
                self.send_header(k, v)
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            # Zero-buffering chunked pass-through (critical for SSE streaming + disconnect propagation).
            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    # Client disconnected: close upstream immediately to abort generation.
                    conn.close()
                    conn = None
                    break
        except OSError as exc:
            try:
                self._send_json(502, {"error": {"message": f"upstream error: {exc}", "type": "upstream_error"}})
            except OSError:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            sup.release_port(model_id)

    def do_GET(self) -> None:
        sup: MultiModelSupervisor = self.server.supervisor  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/health":
            self._send_json(200, {"status": "ok", **sup.status_snapshot()})
            return

        if path == "/v1/status":
            self._send_json(200, sup.status_snapshot())
            return

        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(200, sup.models_openai_payload())
            return

        if path.startswith("/proxy/"):
            rest = path[len("/proxy/"):]
            parts = rest.split("/", 1)
            mid = urllib.parse.unquote(parts[0])
            sub = "/" + (parts[1] if len(parts) > 1 else "")
            if parsed.query:
                sub = f"{sub}?{parsed.query}"
            self._proxy_request(mid, sub, "GET", b"")
            return

        self._send_json(404, {"error": {"message": f"not found: {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        sup: MultiModelSupervisor = self.server.supervisor  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/v1/ram/trim":
            if not self._check_auth():
                return
            self._send_json(200, {"ok": True, "ram_governor": sup.ram_governor.trim_now()})
            return

        if path == "/v1/ram/limit":
            if not self._check_auth():
                return
            body = self._read_body()
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
                return
            pct = sup.ram_governor.set_limit_pct(payload.get("limit_pct", DEFAULT_RAM_LIMIT_PCT))
            self._send_json(200, {"ok": True, "limit_pct": pct, "ram_governor": sup.ram_governor.snapshot()})
            return

        # Control API: POST /v1/models/{id}/load | /unload
        if path.startswith("/v1/models/") and (path.endswith("/load") or path.endswith("/unload")):
            if not self._check_auth():
                return
            body_parts = path[len("/v1/models/"):].rsplit("/", 1)
            if len(body_parts) == 2:
                mid = urllib.parse.unquote(body_parts[0])
                verb = body_parts[1]
                ok, msg = sup.load_model(mid) if verb == "load" else sup.unload_model(mid)
                code = 200 if ok else (404 if msg.startswith("unknown model") else 500)
                self._send_json(code, {"ok": ok, "model": mid, "action": verb, "message": msg})
                return

        if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
            if not self._check_auth():
                return
            body = self._read_body()
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
                return
            mid = str(payload.get("model") or "").strip()
            if not mid:
                self._send_json(400, {"error": {"message": "missing required 'model' field", "type": "invalid_request_error"}})
                return
            upstream = path + (f"?{parsed.query}" if parsed.query else "")
            self._proxy_request(mid, upstream, "POST", body)
            return

        if path.startswith("/proxy/"):
            rest = path[len("/proxy/"):]
            parts = rest.split("/", 1)
            mid = urllib.parse.unquote(parts[0])
            sub = "/" + (parts[1] if len(parts) > 1 else "")
            if parsed.query:
                sub = f"{sub}?{parsed.query}"
            self._proxy_request(mid, sub, "POST", self._read_body())
            return

        self._send_json(404, {"error": {"message": f"not found: {path}", "type": "not_found"}})


def load_router_config(path: Path | str) -> tuple[list[ModelEntry], dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        entries = [ModelEntry.from_dict(item) for item in raw]
        return entries, {}
    if isinstance(raw, dict):
        items = raw.get("models")
        if not isinstance(items, list) or not items:
            raise ValueError("router config must contain a non-empty 'models' array")
        entries = [ModelEntry.from_dict(item) for item in items]
        return entries, raw
    raise ValueError("router config must be a JSON object or list")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="strata franken serve-multi",
        description="Concurrent mixed-vendor multi-model supervisor and OpenAI/Anthropic HTTP router.",
        allow_abbrev=False,
    )
    ap.add_argument("--config", type=Path, required=True, help="Path to franken-models.json")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--api-key", default=None, help="Optional API key required on /v1/* endpoints")
    ap.add_argument("--swap-timeout", type=float, default=30.0,
                    help="Seconds to wait for in-flight requests before unloading a conflicting GPU model")
    ap.add_argument("--no-preload", action="store_true", help="Ignore preload=true flags on startup")
    ap.add_argument("--ram-limit-pct", type=int, default=None,
                    help="Hard system RAM ceiling percentage (25-95, default: 75 when set in config)")
    ap.add_argument("--no-ram-trim", action="store_true",
                    help="Disable automatic post-load / watchdog working-set trim on Windows")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    ns = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    entries, raw_cfg = load_router_config(ns.config)
    api_key = ns.api_key if ns.api_key is not None else raw_cfg.get("api_key")
    ram_pct = ns.ram_limit_pct if ns.ram_limit_pct is not None else raw_cfg.get("ram_limit_pct")
    ram_trim = (not ns.no_ram_trim) and bool(raw_cfg.get("ram_trim_enabled", True))
    ram_hard_cap = bool(raw_cfg.get("ram_hard_cap", True))
    sup = MultiModelSupervisor(
        entries,
        repo_root=REPO_ROOT,
        swap_timeout_s=float(raw_cfg.get("swap_timeout_s", ns.swap_timeout)),
        api_key=str(api_key) if api_key else None,
        ram_limit_pct=int(ram_pct) if ram_pct is not None else None,
        ram_trim_enabled=ram_trim,
        ram_hard_cap=ram_hard_cap,
    )
    if not ns.no_preload:
        sup.preload_all()

    server = FrankenRouterServer((ns.host, ns.port), sup)
    stop_ev = threading.Event()

    def _on_signal(signum, _frame):  # noqa: ANN001
        if not stop_ev.is_set():
            stop_ev.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    print(f"FrankenStrata multi-model router listening on http://{ns.host}:{ns.port} ({len(entries)} models)",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        server.server_close()
        sup.shutdown_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
