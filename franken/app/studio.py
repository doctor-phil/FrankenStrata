#!/usr/bin/env python3
"""FrankenStrata Studio — Cross-OS flexible multi-pool launcher, model selector, and RAM governor UI.

Works on Windows, Linux (Ubuntu/Debian/Arch/Fedora), and macOS (Apple Silicon) using
Python's standard library only (zero Node/Electron/Tkinter dependency):
  - Auto-discovers all GPUs (HIP, SYCL, CUDA, Metal) with accurate 64-bit VRAM,
    CPU threads, and live system RAM.
  - Lets users group 1..N devices into arbitrary hardware pools (separate, pooled,
    or mixed multi-pool such as Pool 1 = GPU 0+1 and Pool 2 = GPU 2) and pick from
    ALL Strata-supported models that fit each pool (downloaded or not).
  - Enforces a configurable System RAM hard limit slider (default 75%) via the
    cross-OS `RamGovernor` (Windows post-load EmptyWorkingSet + physical hard WS
    cap; Linux cgroup v2 + budgets; macOS unified-memory budgets).
  - Owns child router/engine/worker processes cleanly via Windows Job Objects or
    POSIX process groups so closing or stopping never leaves orphaned GPU processes.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from franken.app.catalog import (
    CATALOG,
    CATALOG_BY_KEY,
    default_config_dir,
    default_model_search_dirs,
    discover_local_engines,
    discover_local_models,
    evaluate_model_fit,
)
from franken.app.pool_planner import (
    compile_pools_to_router_config,
    pool_profile_path,
    read_profile_summary,
)
from franken.launcher.franken_launch import (
    AgentLaunchSpec,
    AgentSupervisor,
    SINGLE_FILE_ENGINES,
    agent_binary_name,
    _is_windows,
    discover_gpus,
    resolve_binary,
)
from franken.launcher.ram_governor import (
    DEFAULT_RAM_LIMIT_PCT,
    clamp_ram_limit_pct,
    compute_pool_budgets,
    system_memory_info,
    terminate_windows_tree,
)

UI_HTML_PATH = Path(__file__).with_name("studio_ui.html")


# ---------------------------------------------------------------------------
# Cross-OS owned process tree (Windows Job Object / POSIX session group)
# ---------------------------------------------------------------------------

if sys.platform.startswith("win"):
    from ctypes import wintypes

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD), ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes"
        )]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", _BasicLimits), ("io", _IoCounters),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
        ]

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _K32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    _K32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _K32.SetInformationJobObject.restype = wintypes.BOOL
    _K32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _K32.AssignProcessToJobObject.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL


class OwnedProcessTree:
    """Runs a child process whose entire descendant tree is guaranteed to die on `close()`."""

    def __init__(self, command: Sequence[str], log_fh: Any, cwd: Path = REPO_ROOT) -> None:
        self.proc: subprocess.Popen | None = None
        self._job: Any = None
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        if sys.platform.startswith("win"):
            self._job = _K32.CreateJobObjectW(None, None)
            if not self._job:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                limits = _ExtendedLimits()
                limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                if not _K32.SetInformationJobObject(
                    self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits),
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.proc = subprocess.Popen(
                    list(command), cwd=str(cwd), stdout=log_fh, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=env,
                )
                if not _K32.AssignProcessToJobObject(self._job, int(self.proc._handle)):  # noqa: SLF001
                    raise ctypes.WinError(ctypes.get_last_error())
            except BaseException:
                self.close()
                raise
        else:
            self.proc = subprocess.Popen(
                list(command), cwd=str(cwd), stdout=log_fh, stderr=subprocess.STDOUT,
                start_new_session=True, env=env,
            )

    def poll(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def close(self) -> None:
        if sys.platform.startswith("win"):
            if self._job:
                _K32.CloseHandle(self._job)
                self._job = None
            if self.proc is not None:
                if self.proc.poll() is None:
                    terminate_windows_tree(self.proc.pid)
                    try:
                        self.proc.terminate()
                    except OSError:
                        pass
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        else:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except OSError:
                    try:
                        self.proc.terminate()
                    except OSError:
                        pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except OSError:
                        self.proc.kill()
                    self.proc.wait(timeout=5)
        self.proc = None


# ---------------------------------------------------------------------------
# Studio Controller (state, hardware discovery, persistence, router lifecycle)
# ---------------------------------------------------------------------------

def _default_pools_for_gpus(
    gpus: Sequence[dict[str, Any]],
    local_models: dict[str, dict[str, Any]],
    ram_limit_pct: int,
    total_ram_bytes: int,
    unified_memory: bool,
) -> list[dict[str, Any]]:
    """Builds sensible initial pool(s) from detected hardware and downloaded models."""
    if not gpus:
        return []
    budget = compute_pool_budgets(
        total_ram_bytes or (64 * 1024 ** 3), ram_limit_pct,
        num_simultaneous_pools=len(gpus), unified_memory=unified_memory,
    )
    pools: list[dict[str, Any]] = []
    used_models: set[str] = set()
    for i, g in enumerate(gpus):
        chosen_key = ""
        # Prefer a downloaded model that fits All-VRAM or VRAM+RAM on this GPU.
        for only_downloaded in (True, False):
            for m in CATALOG:
                if only_downloaded and m.key not in local_models:
                    continue
                if m.key in used_models and len(local_models) > 1:
                    continue
                fit = evaluate_model_fit(
                    m, [g], include_cpu=False,
                    ram_budget_gib=budget.per_pool_ram_gib,
                    unified_memory=unified_memory,
                )
                if fit.fits and fit.tier in ("All-VRAM", "Pooled VRAM", "VRAM + RAM"):
                    chosen_key = m.key
                    used_models.add(m.key)
                    break
            if chosen_key:
                break
        if not chosen_key:
            for m in CATALOG:
                fit = evaluate_model_fit(
                    m, [g], include_cpu=False,
                    ram_budget_gib=budget.per_pool_ram_gib,
                    unified_memory=unified_memory,
                )
                if fit.fits:
                    chosen_key = m.key
                    break
        pools.append({
            "id": f"pool-{i + 1}",
            "name": f"Pool {i + 1} ({g['vendor'].upper()})",
            "gpus": [g["id"]],
            "primary_gpu": g["id"],
            "include_cpu": False,
            "cpu_slots": 128,
            "model_key": chosen_key,
            "context": CATALOG_BY_KEY[chosen_key].default_context if chosen_key in CATALOG_BY_KEY else 32768,
            "optimize_cost_model": False,
        })
    return pools


class StudioController:
    """Manages configuration, hardware/model discovery, router process, and install jobs."""

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        repo_root: Path = REPO_ROOT,
        router_port: int = 8080,
        python_exe: str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.config_dir = Path(config_dir) if config_dir else default_config_dir()
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.config_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.config_dir / "studio-config.json"
        self.python_exe = python_exe or sys.executable
        self._lock = threading.RLock()

        self._tree: OwnedProcessTree | None = None
        self._router_log_fh: Any = None
        self._router_log_path: Path | None = None
        self._router_port = int(router_port)
        self._starting = False
        self._last_error = ""
        self._warnings: list[str] = []
        self._active_router_cfg: dict[str, Any] | None = None
        self._install_proc: subprocess.Popen | None = None
        self._install_state: dict[str, Any] = {"running": False, "model_key": None, "log": "", "rc": None}
        self._profile_state: dict[str, Any] = {"running": False, "pool_id": None, "log": "", "rc": None, "profile_path": None}

        self.settings = self._load_settings(default_router_port=router_port)
        self.gpus: list[dict[str, Any]] = []
        self.local_models: dict[str, dict[str, Any]] = {}
        self.local_engines: dict[str, dict[str, str]] = {}
        self.rescan()
        if not self.settings.get("pools"):
            mem = system_memory_info()
            self.settings["pools"] = _default_pools_for_gpus(
                self.gpus, self.local_models,
                self.settings["ram_limit_pct"], mem["total_bytes"], mem["unified_memory"],
            )
            self._save_settings()

    def _load_settings(self, *, default_router_port: int) -> dict[str, Any]:
        base: dict[str, Any] = {
            "ram_limit_pct": DEFAULT_RAM_LIMIT_PCT,
            "ram_trim_enabled": True,
            "ram_hard_cap": True,
            "router_port": int(default_router_port),
            "model_dirs": [],
            "engine_dirs": [],
            "lib_dirs": [],
            "pools": [],
            "simulated_gpus": [],
        }
        if self.settings_path.is_file():
            try:
                loaded = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base.update(loaded)
            except (OSError, ValueError):
                pass
        base["ram_limit_pct"] = clamp_ram_limit_pct(base.get("ram_limit_pct"))
        return base

    def _save_settings(self) -> None:
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.settings, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.settings_path)

    def rescan(self) -> None:
        with self._lock:
            raw_gpus = discover_gpus()
            self.gpus = [
                {
                    "id": f"{g.vendor}:{g.index}",
                    "vendor": g.vendor,
                    "index": g.index,
                    "name": g.name,
                    "vram_bytes": g.vram_bytes,
                    "vram_gib": round(g.vram_bytes / (1024 ** 3), 2),
                    "driver": g.driver,
                    "discrete": g.discrete,
                    "is_display": getattr(g, "is_display", False),
                    "simulated": False,
                }
                for g in raw_gpus
            ]
            # Auto-include sibling engines/models under config_dir if present.
            model_dirs = default_model_search_dirs(self.settings.get("model_dirs") or [])
            eng_dirs = list(self.settings.get("engine_dirs") or [])
            for sub in (self.config_dir / "engines", self.config_dir / "builds"):
                if sub.is_dir() and str(sub) not in eng_dirs:
                    eng_dirs.append(str(sub))
            self.local_models = discover_local_models(model_dirs)
            self.local_engines = discover_local_engines(eng_dirs, repo_root=self.repo_root)

    def all_gpus(self, extra_simulated: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        sims = list(extra_simulated if extra_simulated is not None else (self.settings.get("simulated_gpus") or []))
        return [*self.gpus, *sims]

    def evaluate_pools(
        self,
        pools: Sequence[dict[str, Any]],
        ram_limit_pct: int | None = None,
        simulated_gpus: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mem = system_memory_info()
        pct = clamp_ram_limit_pct(ram_limit_pct if ram_limit_pct is not None else self.settings["ram_limit_pct"])
        n_pools = max(1, len(pools))
        budget = compute_pool_budgets(
            mem["total_bytes"] or (64 * 1024 ** 3),
            pct,
            num_simultaneous_pools=n_pools,
            unified_memory=mem["unified_memory"],
        )
        gpu_map = {g["id"]: g for g in self.all_gpus(simulated_gpus)}
        per_pool: dict[str, dict[str, Any]] = {}
        for i, pool in enumerate(pools):
            pid = str(pool.get("id") or f"pool-{i + 1}")
            g_objs = [gpu_map[gid] for gid in (pool.get("gpus") or []) if gid in gpu_map]
            include_cpu = bool(pool.get("include_cpu", False))
            pref_primary = str(pool.get("primary_gpu") or "").strip() or None
            fits_map: dict[str, Any] = {}
            for m in CATALOG:
                fr = evaluate_model_fit(
                    m, g_objs,
                    include_cpu=include_cpu,
                    ram_budget_gib=budget.per_pool_ram_gib,
                    preferred_primary=pref_primary,
                    unified_memory=mem["unified_memory"],
                )
                local = self.local_models.get(m.key)
                fam_eng = self.local_engines.get(m.engine, {})
                p_v = str(gpu_map[fr.primary_gpu_id]["vendor"]).lower() if fr.primary_gpu_id in gpu_map else ""
                workers = [str(gpu_map[wid]["vendor"]).lower() for wid in fr.worker_gpu_ids]
                workers = [v for v in workers if v in m.pool_worker_backends]
                cpu_worker = bool(include_cpu and "cpu" in m.pool_worker_backends and fam_eng.get("agent-cpu"))
                mixed = bool(workers) or cpu_worker
                has_primary_eng = bool(p_v and fam_eng.get(f"mixed-{p_v}" if mixed else p_v))
                missing_workers = [v for v in workers if not fam_eng.get(f"agent-{v}")]
                blocked = ""
                if not fr.fits:
                    blocked = fr.tier
                elif any(g.get("simulated") for g in g_objs):
                    blocked = "Simulated GPU"
                elif mixed and missing_workers:
                    blocked = f"Needs {'/'.join(missing_workers).upper()} worker"
                elif mixed and not has_primary_eng:
                    blocked = f"Needs {p_v.upper()} {m.engine} engine with worker support"
                elif not has_primary_eng:
                    blocked = f"Needs {p_v.upper()} {m.engine} engine"
                elif m.engram_required and not (local or {}).get("sidecars", {}).get("engram"):
                    blocked = "Needs Engram"
                elif (m.format == "gguf" and m.engine not in SINGLE_FILE_ENGINES
                      and (mixed or (m.engine == "flash-next" and p_v == "sycl"))
                      and not (local or {}).get("sidecars", {}).get("pack")):
                    blocked = "Needs prepared pack"
                fits_map[m.key] = {
                    **fr.to_dict(),
                    "downloaded": bool(local and local.get("downloaded")),
                    "local_path": local.get("path") if local else None,
                    "has_primary_engine": has_primary_eng,
                    "missing_worker_engines": missing_workers,
                    "online_profile": m.engine in SINGLE_FILE_ENGINES,
                    "can_share_hot_experts": bool(mixed and len(workers) == 1 and not cpu_worker
                                                 and not missing_workers and fam_eng.get(f"hot-stride-{p_v}")),
                    "blocked": blocked,
                    "ready_to_launch": bool(fr.fits and local and local.get("downloaded") and not blocked),
                }
            per_pool[pid] = {
                "pool_vram_gib": round(sum(float(g.get("vram_gib", 0.0)) for g in g_objs), 2),
                "ram_share_gib": budget.per_pool_ram_gib,
                "models": fits_map,
            }
        return {
            "budget": {
                "ram_limit_pct": budget.ram_limit_pct,
                "total_ram_gib": budget.total_ram_gib,
                "total_limit_gib": budget.total_limit_gib,
                "os_keep_gib": budget.os_keep_gib,
                "per_pool_ram_gib": budget.per_pool_ram_gib,
                "conversation_cache_mib": budget.conversation_cache_mib,
                "hy4_ram_experts_gb": budget.hy4_ram_experts_gb,
            },
            "pools": per_pool,
        }

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key in ("ram_limit_pct", "ram_trim_enabled", "ram_hard_cap", "router_port",
                        "model_dirs", "engine_dirs", "lib_dirs", "pools", "simulated_gpus"):
                if key in patch:
                    self.settings[key] = patch[key]
            self.settings["ram_limit_pct"] = clamp_ram_limit_pct(self.settings.get("ram_limit_pct"))
            self._router_port = int(self.settings.get("router_port") or 8080)
            self._save_settings()
            if any(k in patch for k in ("model_dirs", "engine_dirs")):
                self.rescan()
            # Push live RAM limit update directly to running router if active!
            if "ram_limit_pct" in patch and self._is_router_alive():
                self._post_router("/v1/ram/limit", {"limit_pct": self.settings["ram_limit_pct"]})
        return dict(self.settings)

    def _is_router_alive(self) -> bool:
        return self._tree is not None and self._tree.poll() is None

    def _get_router_status(self) -> dict[str, Any] | None:
        if not self._is_router_alive():
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self._router_port}/v1/status", timeout=1.5) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def _post_router(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not self._is_router_alive():
            return None
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._router_port}{path}",
                data=json.dumps(body or {}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def launch(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if payload:
                self.update_settings(payload)
            pools = self.settings.get("pools") or []
            # Reject simulated GPUs in live launch with clear explanation.
            sim_ids = {g["id"] for g in (self.settings.get("simulated_gpus") or [])}
            for p in pools:
                bad = [gid for gid in (p.get("gpus") or []) if gid in sim_ids]
                if bad:
                    raise ValueError(f"Pool '{p.get('name')}' contains simulated GPU(s) {bad}; remove them before launching.")

            self.stop()
            port = int(self.settings.get("router_port") or 8080)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as exc:
                    raise RuntimeError(f"Port 127.0.0.1:{port} is already in use by another process.") from exc

            router_cfg, warnings = compile_pools_to_router_config(
                pools,
                gpus=self.gpus,
                local_models=self.local_models,
                local_engines=self.local_engines,
                ram_limit_pct=self.settings["ram_limit_pct"],
                ram_trim_enabled=bool(self.settings.get("ram_trim_enabled", True)),
                ram_hard_cap=bool(self.settings.get("ram_hard_cap", True)),
                host="127.0.0.1",
                port=port,
                cache_root=self.config_dir,
                log_dir=self.logs_dir,
                extra_lib_dirs=self.settings.get("lib_dirs") or [],
                prepare_artifacts=True,
            )
            cfg_path = self.config_dir / "runtime-router.json"
            cfg_path.write_text(json.dumps(router_cfg, indent=2) + "\n", encoding="utf-8")
            self._router_log_path = self.logs_dir / time.strftime("studio-router-%Y%m%d-%H%M%S.log")
            self._router_log_fh = self._router_log_path.open("wb")
            router_script = self.repo_root / "franken" / "launcher" / "franken_router.py"
            cmd = [
                self.python_exe, str(router_script),
                "--config", str(cfg_path),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--ram-limit-pct", str(self.settings["ram_limit_pct"]),
            ]
            if not self.settings.get("ram_trim_enabled", True):
                cmd.append("--no-ram-trim")
            self._tree = OwnedProcessTree(cmd, self._router_log_fh, cwd=self.repo_root)
            self._router_port = port
            self._starting = True
            self._last_error = ""
            self._warnings = warnings
            self._active_router_cfg = router_cfg
            return {"ok": True, "warnings": warnings, "router_url": f"http://127.0.0.1:{port}"}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._tree is not None:
                self._tree.close()
                self._tree = None
            if self._router_log_fh is not None:
                try:
                    self._router_log_fh.close()
                except OSError:
                    pass
                self._router_log_fh = None
            self._starting = False
            self._active_router_cfg = None
        return {"ok": True}

    def trim_ram(self) -> dict[str, Any]:
        res = self._post_router("/v1/ram/trim", {})
        if res is not None:
            return res
        return {"ok": True, "ram_governor": {"total_gib": system_memory_info()["total_gib"], "note": "No active router running."}}

    def install_model(self, model_key: str, *, dry_run: bool = False) -> dict[str, Any]:
        model = CATALOG_BY_KEY.get(model_key)
        if model is None:
            raise ValueError(f"Unknown model key: {model_key}")
        with self._lock:
            if self._install_proc is not None and self._install_proc.poll() is None:
                raise RuntimeError("Another model install/download job is already running.")
            strata_cli = self.repo_root / "terminal" / "strata.py"
            cmd = [
                self.python_exe, str(strata_cli), "launch",
                "--family", model.install_family,
                "--model", model.install_model,
            ]
            if dry_run:
                cmd.append("--plan")
            else:
                cmd.extend(["--yes", "--no-tui"])
            # Direct download into first configured model directory if set.
            mdirs = self.settings.get("model_dirs") or []
            if mdirs:
                p = Path(mdirs[0])
                data_dir = p.parent if p.name.lower() == "models" else p
                cmd.extend(["--data-dir", str(data_dir)])
            self._install_state = {
                "running": True,
                "model_key": model_key,
                "command": " ".join(cmd),
                "log": f"$ {' '.join(cmd)}\n",
                "rc": None,
            }
            self._install_proc = subprocess.Popen(
                cmd, cwd=str(self.repo_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"},
            )
            threading.Thread(target=self._pump_install, daemon=True).start()
            return dict(self._install_state)

    def _pump_install(self) -> None:
        proc = self._install_proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                with self._lock:
                    cur = self._install_state["log"] + line
                    if len(cur) > 32000:
                        cur = cur[-32000:]
                    self._install_state["log"] = cur
        finally:
            rc = proc.wait()
            with self._lock:
                self._install_state["running"] = False
                self._install_state["rc"] = rc
            if rc == 0:
                self.rescan()

    def _find_profiler_bin(self) -> Path | None:
        raw = self.local_engines.get("profiler", {}).get("bin")
        if raw and Path(raw).is_file():
            return Path(raw)
        b, _ = resolve_binary("franken-profile", repo_root=self.repo_root)
        return b

    def profile_pool(self, pool_id: str) -> dict[str, Any]:
        """Runs `franken-profile` for one pool in the background and saves its hw-profile JSON."""
        with self._lock:
            if self._profile_state.get("running"):
                raise RuntimeError("A cost-model profiling job is already running.")
            pools = self.settings.get("pools") or []
            pool = next((p for p in pools if str(p.get("id")) == str(pool_id)), None)
            if pool is None:
                raise ValueError(f"Unknown pool: {pool_id}")
            prof_bin = self._find_profiler_bin()
            if prof_bin is None:
                raise ValueError(
                    "franken-profile binary not found. Build target 'franken-profile' (or add its folder in "
                    "Folders & Engines), or leave 'Optimize cost model' off to learn latencies online."
                )
            gpu_by_id = {g["id"]: g for g in self.gpus}
            gpu_ids = [gid for gid in (pool.get("gpus") or []) if gid in gpu_by_id]
            if not gpu_ids:
                raise ValueError(f"Pool '{pool.get('name')}' has no real local GPUs assigned.")
            model_key = str(pool.get("model_key") or "")
            model = CATALOG_BY_KEY.get(model_key)
            if model is None:
                raise ValueError(f"Pool '{pool.get('name')}' has no model selected.")
            local = self.local_models.get(model.key)
            if not local or not local.get("downloaded"):
                raise ValueError(f"Model '{model.key}' must be downloaded before profiling this pool.")

            primary_id = str(pool.get("primary_gpu") or gpu_ids[0])
            if primary_id not in gpu_by_id:
                primary_id = gpu_ids[0]
            primary = gpu_by_id[primary_id]
            workers = [gpu_by_id[gid] for gid in gpu_ids if gid != primary_id]
            fam_eng = self.local_engines.get(model.engine, {})

            probe_specs: list[AgentLaunchSpec] = []
            for idx, w in enumerate(workers):
                wv = str(w["vendor"]).lower()
                w_bin = fam_eng.get(f"agent-{wv}")
                if not w_bin:
                    raise ValueError(f"Missing {agent_binary_name(model.engine, wv)} binary for worker {w['id']}.")
                probe_specs.append(AgentLaunchSpec(
                    vendor=wv, device_index=int(w.get("index", 0)),
                    shm_name=f"franken_prof_{os.getpid()}_{idx}",
                    slots=0, binary=Path(w_bin),
                ))
            if bool(pool.get("include_cpu", False)):
                cpu_bin = fam_eng.get("agent-cpu")
                if cpu_bin:
                    probe_specs.append(AgentLaunchSpec(
                        vendor="cpu", device_index=0,
                        shm_name=f"franken_prof_{os.getpid()}_cpu",
                        slots=max(16, int(pool.get("cpu_slots", 128) or 128)),
                        binary=Path(cpu_bin),
                    ))

            if model.engine in SINGLE_FILE_ENGINES:
                raise ValueError("The offline profiler needs a prepared pack. Enable online learning for this model.")
            out_path = Path(pool["profile_path"]) if pool.get("profile_path") else pool_profile_path(self.config_dir, str(pool_id), model.key)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            model_path = Path(local["path"])
            pack_arg = str(model_path.parent)
            if model.format == "gguf":
                pack_arg = (local.get("sidecars") or {}).get("pack")
                if not pack_arg:
                    raise ValueError(f"Prepare the Strata pack for {model.key} before profiling.")
            if model.engine == "q4-lite" and model.format == "strata":
                tier = model.variant.split()[0]
                root = self.config_dir / "models" / "qwen4" / "main" / tier.lower()
                model_path, pack_arg = root / f"{tier}.gguf", str(root / "pack")
                if not model_path.is_file() or not (root / "pack" / "native_experts.txt").is_file():
                    raise ValueError(f"Prepare the Strata pack for {model.key} before profiling.")

            cmd = [
                str(prof_bin),
                "--pack", pack_arg,
                "--native", str(model_path),
                "--out", str(out_path),
                "--primary-vendor", str(primary["vendor"]).upper(),
                "--primary-name", str(primary["name"]),
                "--primary-vram-gib", f"{float(primary['vram_gib']):.2f}",
            ]
            for ps in probe_specs:
                cmd.extend(["--agent", ps.shm_name])

            env = dict(os.environ)
            lib_dirs = [d for d in (self.settings.get("lib_dirs") or []) if Path(d).is_dir()]
            if lib_dirs:
                pvar = "PATH" if sys.platform.startswith("win") else (
                    "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
                )
                env[pvar] = os.pathsep.join(lib_dirs + ([env[pvar]] if env.get(pvar) else []))
            for ps in probe_specs:
                ps.env = dict(env)

            self._profile_state = {
                "running": True,
                "pool_id": str(pool_id),
                "profile_path": str(out_path),
                "command": " ".join(cmd),
                "log": f"$ {' '.join(cmd)}\n",
                "rc": None,
            }

            def _run() -> None:
                rc = 1
                sup: AgentSupervisor | None = None
                try:
                    if probe_specs:
                        sup = AgentSupervisor(
                            probe_specs,
                            pack_dir=pack_arg,
                            native_gguf=str(model_path),
                            engine=model.engine,
                            repo_root=self.repo_root,
                        )
                        sup.start()
                    proc = subprocess.Popen(
                        cmd, cwd=str(self.repo_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", env=env,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        with self._lock:
                            cur = self._profile_state["log"] + line
                            self._profile_state["log"] = cur[-32000:] if len(cur) > 32000 else cur
                    rc = proc.wait()
                except Exception as exc:
                    with self._lock:
                        self._profile_state["log"] += f"\nProfiler error: {exc}\n"
                finally:
                    if sup is not None:
                        sup.stop()
                    with self._lock:
                        self._profile_state["running"] = False
                        self._profile_state["rc"] = rc

            threading.Thread(target=_run, name="franken-studio-profiler", daemon=True).start()
            return dict(self._profile_state)

    def read_logs(self) -> dict[str, Any]:
        out: dict[str, str] = {}
        with self._lock:
            paths: list[tuple[str, Path]] = []
            if self._router_log_path and self._router_log_path.is_file():
                paths.append(("router", self._router_log_path))
            if self._active_router_cfg:
                for m in self._active_router_cfg.get("models", []):
                    lp = m.get("log")
                    if lp and Path(lp).is_file():
                        paths.append((str(m.get("id") or "engine"), Path(lp)))
        for name, p in paths:
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
                out[name] = "\n".join(raw.splitlines()[-120:])
            except OSError:
                pass
        return out

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            alive = self._is_router_alive()
            if self._tree is not None and not alive:
                rc = self._tree.poll()
                if rc is not None and not self._last_error:
                    self._last_error = f"Router exited with code {rc}."
                self._starting = False
            router_status = self._get_router_status() if alive else None
            if router_status and router_status.get("loaded_count", 0) > 0:
                self._starting = False
            mem = system_memory_info()
            eval_data = self.evaluate_pools(
                self.settings.get("pools") or [],
                self.settings["ram_limit_pct"],
                self.settings.get("simulated_gpus") or [],
            )
            profiles = {
                str(p.get("id") or f"pool-{i + 1}"): read_profile_summary(
                    Path(p["profile_path"]) if p.get("profile_path") else pool_profile_path(
                        self.config_dir, str(p.get("id") or f"pool-{i + 1}"), p.get("model_key", "")
                    )
                )
                for i, p in enumerate(self.settings.get("pools") or [])
            }
            return {
                "ok": True,
                "os": mem["os"],
                "cpu_count": os.cpu_count() or 1,
                "memory": mem,
                "gpus": self.all_gpus(),
                "catalog": [m.to_dict() for m in CATALOG],
                "local_models": self.local_models,
                "local_engines": self.local_engines,
                "settings": dict(self.settings),
                "evaluation": eval_data,
                "profiles": profiles,
                "profiler_available": self._find_profiler_bin() is not None,
                "profile_job": dict(self._profile_state),
                "session": {
                    "running": alive,
                    "starting": self._starting and alive,
                    "router_url": f"http://127.0.0.1:{self._router_port}",
                    "router_status": router_status,
                    "last_error": self._last_error,
                    "warnings": list(self._warnings),
                },
                "install_job": dict(self._install_state),
            }


# ---------------------------------------------------------------------------
# HTTP Server for Studio UI
# ---------------------------------------------------------------------------

class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], controller: StudioController) -> None:
        self.controller = controller
        self.quit_event = threading.Event()
        super().__init__(addr, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Any) -> None:
        self._send(code, (json.dumps(obj) + "\n").encode("utf-8"), "application/json")

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(n) if n > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object.")
        return data

    def do_GET(self) -> None:
        ctrl: StudioController = self.server.controller  # type: ignore[attr-defined]
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            html = UI_HTML_PATH.read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            self._send_json(200, ctrl.state_snapshot())
            return
        if path == "/api/logs":
            self._send_json(200, {"ok": True, "logs": ctrl.read_logs()})
            return
        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

    def do_POST(self) -> None:
        ctrl: StudioController = self.server.controller  # type: ignore[attr-defined]
        path = urllib.parse.urlsplit(self.path).path
        try:
            body = self._read_json()
            if path == "/api/evaluate":
                res = ctrl.evaluate_pools(
                    body.get("pools") or [],
                    body.get("ram_limit_pct"),
                    body.get("simulated_gpus"),
                )
                self._send_json(200, {"ok": True, **res})
                return
            if path == "/api/settings":
                saved = ctrl.update_settings(body)
                self._send_json(200, {"ok": True, "settings": saved, "state": ctrl.state_snapshot()})
                return
            if path == "/api/rescan":
                ctrl.rescan()
                self._send_json(200, ctrl.state_snapshot())
                return
            if path == "/api/launch":
                res = ctrl.launch(body if body else None)
                self._send_json(200, res)
                return
            if path == "/api/stop":
                self._send_json(200, ctrl.stop())
                return
            if path == "/api/ram/trim":
                self._send_json(200, ctrl.trim_ram())
                return
            if path == "/api/install-model":
                key = str(body.get("model_key") or "")
                dry = bool(body.get("dry_run", False))
                self._send_json(200, {"ok": True, "install_job": ctrl.install_model(key, dry_run=dry)})
                return
            if path == "/api/profile-pool":
                pid = str(body.get("pool_id") or "")
                self._send_json(200, {"ok": True, "profile_job": ctrl.profile_pool(pid)})
                return
            if path == "/api/quit":
                self._send_json(200, {"ok": True})
                srv: StudioServer = self.server  # type: ignore[assignment]
                srv.quit_event.set()
                threading.Thread(target=srv.shutdown, daemon=True).start()
                return
            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
        except (ValueError, RuntimeError, OSError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})


def open_studio_window(url: str) -> None:
    """Opens Studio in an app-style desktop window when Edge/Chrome/Chromium is present, else default browser."""
    if sys.platform.startswith("win"):
        candidates = [
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for exe in candidates:
            if exe.is_file():
                try:
                    subprocess.Popen([str(exe), f"--app={url}", "--window-size=1280,860"])
                    return
                except OSError:
                    pass
    elif sys.platform == "darwin":
        for app in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"):
            if Path(app).is_file():
                try:
                    subprocess.Popen([app, f"--app={url}", "--window-size=1280,860"])
                    return
                except OSError:
                    pass
    else:
        for browser in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            exe = shutil.which(browser)
            if exe:
                try:
                    subprocess.Popen([exe, f"--app={url}", "--window-size=1280,860"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except OSError:
                    pass
    webbrowser.open(url)


def _existing_studio_alive(host: str, port: int) -> bool:
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=1.0)
        conn.request("GET", "/api/state")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except OSError:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="strata franken app",
        description="FrankenStrata cross-OS multi-pool launcher & RAM governor studio.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Studio bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8085, help="Studio HTTP port (default: 8085)")
    ap.add_argument("--router-port", type=int, default=8080, help="Model router HTTP port (default: 8080)")
    ap.add_argument("--config-dir", type=Path, default=None, help="Override config/cache directory")
    ap.add_argument("--no-browser", action="store_true", help="Do not open a browser window automatically")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_arg_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    url = f"http://{ns.host}:{ns.port}"
    if _existing_studio_alive(ns.host, ns.port):
        if not ns.no_browser:
            open_studio_window(url)
        return 0

    ctrl = StudioController(config_dir=ns.config_dir, router_port=ns.router_port)
    server = StudioServer((ns.host, ns.port), ctrl)

    def _on_signal(_signum, _frame):  # noqa: ANN001
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    print(f"FrankenStrata Studio listening on {url}", file=sys.stderr, flush=True)
    if not ns.no_browser:
        threading.Timer(0.35, open_studio_window, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        server.server_close()
        ctrl.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
