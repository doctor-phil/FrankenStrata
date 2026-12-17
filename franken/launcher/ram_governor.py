#!/usr/bin/env python3
"""Cross-OS RAM budgeting, selected working-set controls, and a latched safety stop.

The percentage is a monitored system-RAM budget, not an OS-enforced global cap.
Windows can migrate idle GPU allocations into host memory independently of the
engine's allocation budgets. When configured, the safety callback stops managed
pools at the budget, including active requests; sampling can briefly overshoot.
Working-set controls alone cannot bound GPU-driver memory or guarantee speed.

- Windows:
  1. Immediately trims managed engine/worker working sets (`EmptyWorkingSet`)
     after each model finishes loading into VRAM. Clean file-mapped pages move to
     the OS Standby Cache (still warm in RAM, zero SSD reads, counted as available
     by Windows), while locked/pinned DMA buffers remain untouched.
  2. Applies an OS-enforced physical working-set ceiling
     (`SetProcessWorkingSetSizeEx` with `QUOTA_LIMITS_HARDWS_MAX_ENABLE`)
     proportional to the user's RAM limit slider. Unlike `JOB_OBJECT_LIMIT_JOB_MEMORY`,
     this controls selected per-process working sets, not total system RAM.
  3. Continuously monitors system RAM and managed working sets, trimming cold
     mapped pages back to Standby whenever RAM approaches the user's ceiling.
- Linux:
  Optionally wraps child servers in a user cgroup v2 scope (`systemd-run --user
  --scope -p MemoryHigh=... -p MemoryMax=...`) so the kernel reclaims cold page
  cache cleanly at the configured ceiling, paired with per-engine RAM budgets.
- macOS:
  Reads live physical/unified memory via `sysctl`/`vm_stat` and computes
  unified-memory-safe engine budgets without double-counting VRAM and RAM.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

GIB = 1024 ** 3
MIB = 1024 ** 2

MIN_RAM_LIMIT_PCT = 25
MAX_RAM_LIMIT_PCT = 95
DEFAULT_RAM_LIMIT_PCT = 75

# Win32 constants for working-set enforcement and process tree inspection.
_PROCESS_QUERY_INFORMATION = 0x0400
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_VM_READ = 0x0010
_PROCESS_TERMINATE = 0x0001
_PROCESS_ALL_WS = _PROCESS_QUERY_INFORMATION | _PROCESS_SET_QUOTA | _PROCESS_VM_READ
_TH32CS_SNAPPROCESS = 0x00000002
_QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x00000002
_QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000008
_QUOTA_LIMITS_HARDWS_MAX_DISABLE = 0x00000010


def _os_name(platform_override: str | None = None) -> str:
    p = (platform_override or sys.platform).lower()
    if p.startswith("win"):
        return "windows"
    if p == "darwin" or p.startswith("mac"):
        return "macos"
    return "linux"


def _is_apple_silicon(platform_override: str | None = None) -> bool:
    if _os_name(platform_override) != "macos":
        return False
    return platform.machine().lower() in ("arm64", "aarch64")


# ---------------------------------------------------------------------------
# Cross-OS live system memory & process-tree inspection
# ---------------------------------------------------------------------------

if sys.platform.startswith("win"):
    from ctypes import wintypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _PSAPI = ctypes.WinDLL("psapi", use_last_error=True)

    _K32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    _K32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    _K32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _K32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _K32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _K32.Process32FirstW.restype = wintypes.BOOL
    _K32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _K32.Process32NextW.restype = wintypes.BOOL
    _K32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _K32.OpenProcess.restype = wintypes.HANDLE
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.TerminateProcess.restype = wintypes.BOOL
    _K32.SetProcessWorkingSetSizeEx.argtypes = [
        wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD,
    ]
    _K32.SetProcessWorkingSetSizeEx.restype = wintypes.BOOL
    _PSAPI.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    _PSAPI.EmptyWorkingSet.restype = wintypes.BOOL
    _PSAPI.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD,
    ]
    _PSAPI.GetProcessMemoryInfo.restype = wintypes.BOOL


def system_memory_info(platform_override: str | None = None) -> dict[str, Any]:
    """Returns live host physical RAM stats: total/available/used bytes, GiB, and used_pct."""
    osn = _os_name(platform_override)
    total = 0
    avail = 0

    if osn == "windows" and sys.platform.startswith("win"):
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if _K32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            total = int(ms.ullTotalPhys)
            avail = int(ms.ullAvailPhys)
    elif osn == "linux":
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split(":")
                    if len(parts) == 2:
                        tok = parts[1].strip().split()
                        if tok and tok[0].isdigit():
                            info[parts[0].strip()] = int(tok[0]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
        except OSError:
            pass
    elif osn == "macos":
        try:
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            total = int(raw)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=3)
            page_size = 16384
            counts: dict[str, int] = {}
            for line in vm.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
                elif ":" in line:
                    k, v = line.split(":", 1)
                    v = v.strip().rstrip(".")
                    if v.isdigit():
                        counts[k.strip().lower()] = int(v)
            free_pages = (
                counts.get("pages free", 0)
                + counts.get("pages speculative", 0)
                + counts.get("pages inactive", 0)
                + counts.get("pages purgeable", 0)
            )
            avail = min(total, free_pages * page_size) if total > 0 else free_pages * page_size
        except (OSError, ValueError, subprocess.SubprocessError):
            avail = total // 2 if total > 0 else 0

    used = max(0, total - avail)
    used_pct = (100.0 * used / total) if total > 0 else 0.0
    return {
        "os": osn,
        "unified_memory": _is_apple_silicon(platform_override),
        "total_bytes": total,
        "available_bytes": avail,
        "used_bytes": used,
        "total_gib": round(total / GIB, 2),
        "available_gib": round(avail / GIB, 2),
        "used_gib": round(used / GIB, 2),
        "used_pct": round(used_pct, 1),
    }


def _windows_parent_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    if not sys.platform.startswith("win"):
        return children
    snap = _K32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return children
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _K32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            ok = _K32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _K32.CloseHandle(snap)
    return children


def _posix_parent_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    if sys.platform.startswith("linux") and os.path.isdir("/proc"):
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    with open(f"/proc/{pid}/stat", encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                    rp = txt.rfind(")")
                    if rp > 0:
                        fields = txt[rp + 2:].split()
                        if len(fields) >= 2 and fields[1].isdigit():
                            children.setdefault(int(fields[1]), []).append(pid)
                except OSError:
                    continue
            return children
        except OSError:
            pass
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True, timeout=3)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                children.setdefault(int(parts[1]), []).append(int(parts[0]))
    except (OSError, subprocess.SubprocessError):
        pass
    return children


def descendant_pids(root_pids: Iterable[int], *, include_roots: bool = True) -> list[int]:
    """Returns all live descendant PIDs of `root_pids` (BFS order, leaves last)."""
    roots = [int(p) for p in root_pids if p and int(p) > 0]
    if not roots:
        return []
    cmap = _windows_parent_map() if sys.platform.startswith("win") else _posix_parent_map()
    seen: set[int] = set()
    order: list[int] = []
    queue = list(roots)
    for r in roots:
        seen.add(r)
        if include_roots:
            order.append(r)
    while queue:
        cur = queue.pop(0)
        for child in cmap.get(cur, ()):
            if child not in seen:
                seen.add(child)
                order.append(child)
                queue.append(child)
    return order


def process_memory_bytes(pid: int) -> tuple[int, int]:
    """Returns `(working_set_bytes, private_bytes)` for `pid` (`(0, 0)` if exited)."""
    if pid <= 0:
        return 0, 0
    if sys.platform.startswith("win"):
        h = _K32.OpenProcess(_PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, int(pid))
        if not h:
            return 0, 0
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if _PSAPI.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize), int(pmc.PagefileUsage)
            return 0, 0
        finally:
            _K32.CloseHandle(h)
    ws = process_working_set_bytes(pid)
    return ws, ws


def should_trim_process(ws_bytes: int, private_bytes: int, *, min_mapped_bytes: int = GIB) -> bool:
    """True only when a process holds substantial clean file-mapped bloat (`WS - Private`).

    On Windows, calling `EmptyWorkingSet` on a process whose working set is purely
    private dirty RAM (`VirtualAlloc` expert arenas like Hy4, or GPU workers) forces
    active pages into the Modified Page List / pagefile and tanks throughput. By
    contrast, trimming clean `MapViewOfFile` bloat (`WS > Private + 1 GiB`, like Qwen4)
    evicts already-in-VRAM file pages cleanly to OS Standby Cache with zero disk I/O.
    """
    return int(ws_bytes) > int(private_bytes) + int(min_mapped_bytes)


def process_working_set_bytes(pid: int) -> int:
    """Returns current physical RAM working set / RSS of `pid` in bytes (0 if exited)."""
    if pid <= 0:
        return 0
    if sys.platform.startswith("win"):
        h = _K32.OpenProcess(_PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, int(pid))
        if not h:
            return 0
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if _PSAPI.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
            return 0
        finally:
            _K32.CloseHandle(h)
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        tok = line.split()
                        if len(tok) >= 2 and tok[1].isdigit():
                            return int(tok[1]) * 1024
        except OSError:
            return 0
        return 0
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=2).strip()
        return int(out) * 1024 if out.isdigit() else 0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def trim_process_tree(root_pids: Iterable[int], *, min_mapped_bytes: int = GIB) -> int:
    """Trims dead file-mapped pages from managed Windows processes to Standby Cache.

    Only trims processes whose working set exceeds private commit by at least
    `min_mapped_bytes`, protecting private `VirtualAlloc` arenas (e.g. Hy4 CPU
    experts) and GPU agent workers from being paged out to `pagefile.sys`.
    Returns the number of processes trimmed. No-op (returns 0) on POSIX.
    """
    if not sys.platform.startswith("win"):
        return 0
    pids = descendant_pids(root_pids, include_roots=True)
    trimmed = 0
    for pid in pids:
        if pid == os.getpid():
            continue
        ws, priv = process_memory_bytes(pid)
        if not should_trim_process(ws, priv, min_mapped_bytes=min_mapped_bytes):
            continue
        h = _K32.OpenProcess(_PROCESS_ALL_WS, False, pid)
        if not h:
            continue
        try:
            if _PSAPI.EmptyWorkingSet(h):
                trimmed += 1
        finally:
            _K32.CloseHandle(h)
    return trimmed


def apply_hard_working_set_cap(
    root_pids: Iterable[int],
    max_ws_bytes: int,
    min_ws_bytes: int = 32 * MIB,
) -> int:
    """Applies a physical RAM working-set hard ceiling on Windows (`QUOTA_LIMITS_HARDWS_MAX_ENABLE`).

    Only caps processes that carry clean file-mapped working-set bloat (`WS > Private`)
    and never sets a ceiling below `private_bytes + 2 GiB`, preventing Windows from
    paging active private `VirtualAlloc` arenas or GPU workers to disk.
    """
    if not sys.platform.startswith("win") or max_ws_bytes <= 0:
        return 0
    pids = descendant_pids(root_pids, include_roots=True)
    capped = 0
    flags = _QUOTA_LIMITS_HARDWS_MAX_ENABLE | _QUOTA_LIMITS_HARDWS_MIN_DISABLE
    for pid in pids:
        if pid == os.getpid():
            continue
        ws, priv = process_memory_bytes(pid)
        if not should_trim_process(ws, priv, min_mapped_bytes=512 * MIB):
            continue
        effective_max = max(int(max_ws_bytes), int(priv) + 2 * GIB)
        min_ws = max(16 * MIB, min(int(min_ws_bytes), effective_max // 2))
        max_ws = max(min_ws + 16 * MIB, effective_max)
        h = _K32.OpenProcess(_PROCESS_ALL_WS, False, pid)
        if not h:
            continue
        try:
            if _K32.SetProcessWorkingSetSizeEx(h, min_ws, max_ws, flags):
                capped += 1
        finally:
            _K32.CloseHandle(h)
    return capped


def terminate_windows_tree(root_pid: int) -> int:
    """Force-terminates all descendants of `root_pid` on Windows (leaves first)."""
    if not sys.platform.startswith("win") or root_pid <= 0:
        return 0
    pids = list(reversed(descendant_pids([root_pid], include_roots=True)))
    killed = 0
    for pid in pids:
        if pid == os.getpid():
            continue
        h = _K32.OpenProcess(_PROCESS_TERMINATE, False, pid)
        if not h:
            continue
        try:
            if _K32.TerminateProcess(h, 1):
                killed += 1
        finally:
            _K32.CloseHandle(h)
    return killed


def linux_cgroup_prefix(
    limit_bytes: int,
    *,
    high_bytes: int | None = None,
    platform_override: str | None = None,
) -> list[str]:
    """Returns a `systemd-run --user --scope` prefix for cgroup v2 RAM capping on Linux when available."""
    if _os_name(platform_override) != "linux" or limit_bytes <= 0:
        return []
    if not shutil.which("systemd-run"):
        return []
    if platform_override is None:
        try:
            probe = subprocess.run(
                ["systemd-run", "--user", "--scope", "-q", "true"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3,
            )
            if probe.returncode != 0:
                return []
        except (OSError, subprocess.SubprocessError):
            return []
    high = int(high_bytes) if high_bytes and high_bytes > 0 else int(limit_bytes * 0.90)
    return [
        "systemd-run", "--user", "--scope", "-q",
        "-p", f"MemoryHigh={max(256 * MIB, high)}",
        "-p", f"MemoryMax={max(512 * MIB, int(limit_bytes))}",
        "--",
    ]


# ---------------------------------------------------------------------------
# Multi-pool RAM budget calculation
# ---------------------------------------------------------------------------

def clamp_ram_limit_pct(pct: float | int | None) -> int:
    if pct is None:
        return DEFAULT_RAM_LIMIT_PCT
    try:
        v = int(round(float(pct)))
    except (TypeError, ValueError):
        return DEFAULT_RAM_LIMIT_PCT
    return max(MIN_RAM_LIMIT_PCT, min(MAX_RAM_LIMIT_PCT, v))


@dataclass(frozen=True)
class PoolRamBudget:
    ram_limit_pct: int
    total_ram_gib: float
    total_limit_gib: float
    os_keep_gib: int
    per_pool_ram_gib: float
    conversation_cache_mib: int
    hy4_ram_experts_gb: int
    ling32_ram_budget_gib: int
    flash_next_resident_gib: int
    hard_ws_per_proc_bytes: int


def compute_pool_budgets(
    total_ram_bytes: int,
    ram_limit_pct: int = DEFAULT_RAM_LIMIT_PCT,
    *,
    num_simultaneous_pools: int = 1,
    os_baseline_bytes: int | None = None,
    unified_memory: bool = False,
) -> PoolRamBudget:
    """Divides the user's hard RAM percentage ceiling cleanly across N concurrent pools.

    These are allocation targets, not a guarantee of free system RAM. Driver
    backing, idle GPU eviction, and other apps must be covered by the safety stop.
    """
    pct = clamp_ram_limit_pct(ram_limit_pct)
    n_pools = max(1, int(num_simultaneous_pools))
    total_gib = max(8.0, float(total_ram_bytes) / GIB)
    total_limit_gib = total_gib * (pct / 100.0)
    os_keep_gib = max(4, int(round(total_gib - total_limit_gib)))

    # Estimate non-Franken OS/apps baseline (~8 GiB default, or measured minus managed).
    base_gib = (float(os_baseline_bytes) / GIB) if os_baseline_bytes is not None else min(10.0, total_gib * 0.15)
    # Available host RAM strictly for FrankenStrata pools inside the user's slider ceiling.
    usable_for_pools = max(4.0, total_limit_gib - max(4.0, base_gib))
    if unified_memory:
        # Apple Silicon shares VRAM + RAM in one pool: keep extra headroom for Metal buffers.
        usable_for_pools = max(4.0, usable_for_pools - 4.0)

    per_pool = usable_for_pools / n_pools

    # Conversation cache: keep snappy prompt reuse without letting N pools grab 14.5 GiB each.
    conv_mib = int(min(4096, max(512, round((per_pool * 0.12) * 1024 / 256) * 256)))

    # Engine-specific host expert budgets inside each pool's RAM share.
    hy4_ram = max(2, min(int(per_pool * 0.65), int(total_limit_gib * 0.52)))
    ling32_ram = max(4, int(per_pool * 0.65))
    flash_res = max(4, int(per_pool * 0.70))

    # Per-process hard physical working-set ceiling on Windows:
    # Leaves generous room for active hot CPU-miss experts + private runtime (~4-12 GiB)
    # while preventing 26 GiB dead-mmap accumulation from ever breaching the user's slider.
    hard_ws_gib = max(4.0, min(per_pool, usable_for_pools / max(1, n_pools)))
    return PoolRamBudget(
        ram_limit_pct=pct,
        total_ram_gib=round(total_gib, 2),
        total_limit_gib=round(total_limit_gib, 2),
        os_keep_gib=os_keep_gib,
        per_pool_ram_gib=round(per_pool, 2),
        conversation_cache_mib=conv_mib,
        hy4_ram_experts_gb=hy4_ram,
        ling32_ram_budget_gib=ling32_ram,
        flash_next_resident_gib=flash_res,
        hard_ws_per_proc_bytes=int(hard_ws_gib * GIB),
    )


# ---------------------------------------------------------------------------
# Background RamGovernor (integrated into MultiModelSupervisor)
# ---------------------------------------------------------------------------

class RamGovernor:
    """Monitors RAM budgets, with an optional latched emergency stop for managed pools."""

    def __init__(
        self,
        get_root_pids: Callable[[], Sequence[int]],
        *,
        limit_pct: int = DEFAULT_RAM_LIMIT_PCT,
        trim_enabled: bool = True,
        hard_cap_enabled: bool = True,
        poll_interval_s: float = 2.0,
        on_limit_exceeded: Callable[[str], None] | None = None,
    ) -> None:
        self._get_root_pids = get_root_pids
        self._lock = threading.Lock()
        self._limit_pct = clamp_ram_limit_pct(limit_pct)
        self._trim_enabled = bool(trim_enabled)
        self._hard_cap_enabled = bool(hard_cap_enabled)
        self._poll_interval_s = max(0.5, float(poll_interval_s))
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._trims_performed = 0
        self._last_trim_at = 0.0
        self._last_reclaimed_gib = 0.0
        self._total_reclaimed_gib = 0.0
        self._hard_capped_pids = 0
        self._last_managed_ws_bytes = 0
        self._on_limit_exceeded = on_limit_exceeded
        self._limit_stop_reason = ""

    @property
    def limit_pct(self) -> int:
        with self._lock:
            return self._limit_pct

    def set_limit_pct(self, pct: int) -> int:
        clamped = clamp_ram_limit_pct(pct)
        with self._lock:
            self._limit_pct = clamped
        self.enforce_once(force_trim=False)
        return clamped

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(target=self._run_loop, name="franken-ram-governor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._thread = None

    def _compute_ws_cap_bytes(self, total_bytes: int, n_roots: int) -> int:
        with self._lock:
            pct = self._limit_pct
        budget = compute_pool_budgets(total_bytes, pct, num_simultaneous_pools=max(1, n_roots))
        return budget.hard_ws_per_proc_bytes

    def on_model_loaded(self, root_pid: int | None) -> None:
        """Called right after a model finishes loading into VRAM.

        Immediately evicts dead already-in-VRAM mapped file pages to OS Standby Cache
        and applies the Windows physical working-set ceiling to the new process tree.
        """
        if not root_pid or root_pid <= 0:
            return
        info = system_memory_info()
        with self._lock:
            do_trim = self._trim_enabled
            do_cap = self._hard_cap_enabled
        if do_trim:
            before_ws = sum(process_working_set_bytes(p) for p in descendant_pids([root_pid]))
            trimmed = trim_process_tree([root_pid])
            if trimmed > 0:
                after_ws = sum(process_working_set_bytes(p) for p in descendant_pids([root_pid]))
                reclaimed = max(0, before_ws - after_ws) / GIB
                with self._lock:
                    self._trims_performed += 1
                    self._last_trim_at = time.time()
                    self._last_reclaimed_gib = round(reclaimed, 2)
                    self._total_reclaimed_gib = round(self._total_reclaimed_gib + reclaimed, 2)
        if do_cap and info["total_bytes"] > 0:
            roots = list(self._get_root_pids())
            cap_bytes = self._compute_ws_cap_bytes(info["total_bytes"], max(1, len(roots)))
            capped = apply_hard_working_set_cap([root_pid], cap_bytes)
            with self._lock:
                self._hard_capped_pids = capped

    def trim_now(self) -> dict[str, Any]:
        """Explicit on-demand working-set trim of all active managed model trees."""
        return self.enforce_once(force_trim=True)

    def enforce_once(self, *, force_trim: bool = False) -> dict[str, Any]:
        roots = [int(p) for p in self._get_root_pids() if p and int(p) > 0]
        info = system_memory_info()
        all_pids = descendant_pids(roots, include_roots=True) if roots else []
        managed_ws = sum(process_working_set_bytes(p) for p in all_pids) if all_pids else 0
        with self._lock:
            self._last_managed_ws_bytes = managed_ws
            pct = self._limit_pct
            do_trim = self._trim_enabled
            do_cap = self._hard_cap_enabled

        total_bytes = info["total_bytes"]
        limit_bytes = int(total_bytes * (pct / 100.0)) if total_bytes > 0 else 0
        if roots and do_cap and limit_bytes and info["used_bytes"] >= limit_bytes and self._on_limit_exceeded:
            with self._lock:
                first_stop = not self._limit_stop_reason
                if first_stop:
                    self._limit_stop_reason = (
                        f"RAM safety stop: system usage reached {info['used_gib']:.2f} GiB "
                        f"(budget {limit_bytes / GIB:.2f} GiB, {pct}%). "
                        "Pools were stopped to protect the desktop. Automatic reload is disabled; "
                        "reduce the allocation or resolve the GPU residency issue before relaunching."
                    )
                reason = self._limit_stop_reason
            if first_stop:
                self._on_limit_exceeded(reason)
                with self._lock:
                    self._last_managed_ws_bytes = 0
            return self.snapshot()
        # Trigger proactive trim slightly below the hard limit (at 95% of slider or >= limit_pct)
        # so Windows never reaches Modified Page List saturation.
        over_sys = total_bytes > 0 and info["used_pct"] >= max(20.0, pct - 3.0)
        cap_per_proc = self._compute_ws_cap_bytes(total_bytes, max(1, len(roots))) if total_bytes > 0 else 0
        over_managed = cap_per_proc > 0 and managed_ws > cap_per_proc * max(1, len(roots))

        if roots and do_cap and cap_per_proc > 0:
            capped = apply_hard_working_set_cap(roots, cap_per_proc)
            with self._lock:
                self._hard_capped_pids = capped

        with self._lock:
            since_last = time.time() - self._last_trim_at
        can_auto_trim = do_trim and (over_sys or over_managed) and since_last >= 15.0
        if roots and (force_trim or can_auto_trim):
            trimmed = trim_process_tree(roots)
            if trimmed > 0:
                after_ws = sum(process_working_set_bytes(p) for p in descendant_pids(roots, include_roots=True))
                reclaimed = max(0, managed_ws - after_ws) / GIB
                with self._lock:
                    self._trims_performed += 1
                    self._last_trim_at = time.time()
                    self._last_reclaimed_gib = round(reclaimed, 2)
                    self._total_reclaimed_gib = round(self._total_reclaimed_gib + reclaimed, 2)
                    self._last_managed_ws_bytes = after_ws
                info = system_memory_info()

        return self.snapshot(mem_info=info, limit_bytes=limit_bytes)

    def _run_loop(self) -> None:
        while not self._stop_ev.wait(self._poll_interval_s):
            try:
                self.enforce_once(force_trim=False)
            except Exception:
                logging.getLogger(__name__).exception("FrankenStrata RAM governor failed")

    def snapshot(
        self,
        *,
        mem_info: dict[str, Any] | None = None,
        limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        info = mem_info or system_memory_info()
        with self._lock:
            pct = self._limit_pct
            trims = self._trims_performed
            last_trim = self._last_trim_at
            last_rec = self._last_reclaimed_gib
            tot_rec = self._total_reclaimed_gib
            capped = self._hard_capped_pids
            managed_ws = self._last_managed_ws_bytes
            trim_on = self._trim_enabled
            cap_on = self._hard_cap_enabled
            stop_reason = self._limit_stop_reason
        lim_b = limit_bytes if limit_bytes is not None else int(info["total_bytes"] * (pct / 100.0))
        osn = info["os"]
        mode = (
            "windows-ram-budget+working-set-controls"
            if osn == "windows"
            else ("macos-unified-budget" if osn == "macos" else "linux-cgroup+budget")
        )
        return {
            "os": osn,
            "mode": mode,
            "unified_memory": info["unified_memory"],
            "limit_pct": pct,
            "limit_gib": round(lim_b / GIB, 2),
            "total_gib": info["total_gib"],
            "used_gib": info["used_gib"],
            "available_gib": info["available_gib"],
            "used_pct": info["used_pct"],
            "managed_ws_gib": round(managed_ws / GIB, 2),
            "trim_enabled": trim_on,
            "hard_cap_enabled": cap_on,
            "hard_capped_processes": capped,
            "trims_performed": trims,
            "last_reclaimed_gib": last_rec,
            "total_reclaimed_gib": tot_rec,
            "last_trim_at": last_trim or None,
            "safety_stop_enabled": cap_on and self._on_limit_exceeded is not None,
            "safety_stop_reason": stop_reason or None,
        }
