#!/usr/bin/env python3
"""franken_launch.py — Unified mixed-hardware launcher and agent supervisor for FrankenStrata.

Discovers AMD (HIP), Intel (SYCL), NVIDIA (CUDA), and Apple (Metal) GPUs across
Linux, Windows, and macOS, loads or generates franken-hw-profile.json, selects
Primary and Agent tiers, supervises franken-agent-<vendor> subprocesses (native
bundled binaries or strata-sycl-dev Docker fallback on Linux), forwards
--franken-* flags to the primary engine (Flash-Next, Qwen4 q4_lite, or Ling-3.2),
and guarantees clean teardown and shm cleanup on exit or error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
PCI_VENDOR_AMD = "0x1002"
PCI_VENDOR_INTEL = "0x8086"
PCI_VENDOR_NVIDIA = "0x10de"

# Known Intel discrete Arc PCI device ID prefixes (Alchemist DG2 0x56xx, Battlemage BMG 0xe2xx).
INTEL_DISCRETE_PREFIXES = ("0x56", "0xe2")


@dataclass
class DiscoveredGpu:
    vendor: str           # "hip", "sycl", "cuda"
    index: int
    name: str
    vram_bytes: int
    driver: str = ""
    pci_id: str = ""
    drm_card: str = ""
    discrete: bool = True
    is_display: bool = False


@dataclass
class AgentLaunchSpec:
    vendor: str           # "sycl", "hip", "cuda", "cpu"
    device_index: int
    shm_name: str
    slots: int = 0
    device_name: str = ""
    use_docker: bool = False
    docker_image: str = "strata-sycl-dev:latest"
    binary: Path | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class LaunchPlan:
    primary: DiscoveredGpu | None
    agents: list[AgentLaunchSpec]
    profile_path: Path | None = None
    cost_model: str = "on"
    adapt_swaps: int | None = None
    deadline_ms: float | None = None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _read_int(path: Path) -> int:
    txt = _read_text(path)
    if not txt:
        return 0
    try:
        return int(txt, 0)
    except ValueError:
        return 0


def _read_kfd_gpu_vram(kfd_nodes: Path) -> list[tuple[str, int]]:
    """Returns (name, vram_bytes) entries for discrete KFD GPU nodes."""
    out: list[tuple[str, int]] = []
    if not kfd_nodes.is_dir():
        return out
    for node in sorted(kfd_nodes.iterdir()):
        props = _read_text(node / "properties")
        if not props:
            continue
        kv: dict[str, str] = {}
        for line in props.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                kv[parts[0]] = parts[1]
        if int(kv.get("simd_count", "0")) <= 0:
            continue
        vram = 0
        mem_dir = node / "mem_banks"
        if mem_dir.is_dir():
            for bank in sorted(mem_dir.iterdir()):
                bp = _read_text(bank / "properties")
                bkv = {p.split()[0]: p.split()[1] for p in bp.splitlines() if len(p.split()) >= 2}
                # heap_type 1 = FB_PUBLIC, 2 = FB_PRIVATE (VRAM)
                if bkv.get("heap_type") in ("1", "2"):
                    vram += int(bkv.get("size_in_bytes", "0"))
        raw_name = _read_text(node / "name")
        gfx_ver = kv.get("gfx_target_version", "")
        if not raw_name or raw_name.lower() == "ip discovery":
            try:
                gv = int(gfx_ver)
                gfx_tag = f"gfx{gv // 10000}{(gv // 100) % 100:x}{gv % 100:x}"
            except ValueError:
                gfx_tag = gfx_ver
            name = f"AMD Radeon ({gfx_tag})" if gfx_tag else "AMD Radeon GPU"
        else:
            name = raw_name
        out.append((name, vram))
    return out


def _is_windows(platform_override: str | None = None) -> bool:
    return (platform_override or sys.platform).startswith("win")


def _is_macos(platform_override: str | None = None) -> bool:
    return (platform_override or sys.platform) == "darwin"


def _exe_name(base: str, platform_override: str | None = None) -> str:
    if _is_windows(platform_override) and not base.lower().endswith(".exe"):
        return base + ".exe"
    return base


def _parse_vram_text(raw: str) -> int:
    """Parses strings like '24 GB', '32768 MB', or '25769803776' into bytes."""
    txt = str(raw or "").strip()
    if not txt:
        return 0
    parts = txt.split()
    try:
        val = float(parts[0].replace(",", ""))
    except ValueError:
        return 0
    unit = parts[1].upper() if len(parts) > 1 else ""
    if unit in ("TB", "TIB"):
        return int(val * (1024 ** 4))
    if unit in ("GB", "GIB"):
        return int(val * (1024 ** 3))
    if unit in ("MB", "MIB"):
        return int(val * (1024 ** 2))
    if unit in ("KB", "KIB"):
        return int(val * 1024)
    return int(val)


def _discover_gpus_windows(
    nvidia_smi_rows: Sequence[str] | None = None,
    strata_device_json: str | None = None,
    win32_controllers: Sequence[dict] | None = None,
) -> list[DiscoveredGpu]:
    """Discovers CUDA, HIP, and SYCL GPUs on Windows via nvidia-smi, strata-device.exe, and CIM."""
    gpus: list[DiscoveredGpu] = []
    vendor_counts = {"hip": 0, "sycl": 0, "cuda": 0}

    # 1. nvidia-smi (most accurate NVIDIA VRAM & index)
    nv_rows: list[str] = []
    if nvidia_smi_rows is not None:
        nv_rows = list(nvidia_smi_rows)
    elif shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if r.returncode == 0:
                nv_rows = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        except OSError:
            pass

    for row in nv_rows:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            n_idx = int(parts[0])
            n_vram = int(float(parts[2])) * (1024 * 1024)
        except ValueError:
            continue
        gpus.append(DiscoveredGpu(
            vendor="cuda", index=n_idx, name=parts[1], vram_bytes=n_vram,
            driver="nvidia", discrete=True,
        ))
        vendor_counts["cuda"] = max(vendor_counts["cuda"], n_idx + 1)

    # 2. strata-device.exe --list-devices (if present or injected)
    sd_raw = strata_device_json
    if sd_raw is None:
        sd_exe = shutil.which("strata-device.exe") or shutil.which("strata-device")
        if sd_exe:
            try:
                r = subprocess.run([sd_exe, "--list-devices"], capture_output=True, text=True, timeout=5, check=False)
                if r.returncode == 0:
                    sd_raw = r.stdout.strip()
            except OSError:
                pass
    if sd_raw:
        try:
            parsed = json.loads(sd_raw)
            items = parsed.get("devices", parsed) if isinstance(parsed, dict) else parsed
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    v = str(item.get("backend") or item.get("vendor") or "").lower()
                    if v in ("amd", "rocm"):
                        v = "hip"
                    elif v in ("intel", "oneapi", "level_zero"):
                        v = "sycl"
                    elif v in ("nvidia",):
                        v = "cuda"
                    if v not in ("cuda", "hip", "sycl"):
                        continue
                    idx = int(item.get("index", vendor_counts[v]))
                    if any(g.vendor == v and g.index == idx for g in gpus):
                        continue
                    vram = int(item.get("vram_bytes") or 0)
                    if vram == 0 and item.get("vram_mib"):
                        vram = int(float(item["vram_mib"]) * 1024 * 1024)
                    name = str(item.get("name") or f"{v.upper()} GPU {idx}")
                    gpus.append(DiscoveredGpu(
                        vendor=v, index=idx, name=name, vram_bytes=vram,
                        driver=str(item.get("driver") or v),
                        pci_id=str(item.get("pci_id") or ""),
                        discrete=bool(item.get("discrete", vram == 0 or vram >= (2 << 30))),
                    ))
                    vendor_counts[v] = max(vendor_counts[v], idx + 1)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    reg_vram: dict[str, int] = {}
    if win32_controllers is None and sys.platform.startswith("win"):
        try:
            import winreg
            base_path = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_path) as root:
                ridx = 0
                while True:
                    try:
                        sub = winreg.EnumKey(root, ridx)
                        ridx += 1
                    except OSError:
                        break
                    if not sub.isdigit():
                        continue
                    try:
                        with winreg.OpenKey(root, sub) as k:
                            desc, _ = winreg.QueryValueEx(k, "DriverDesc")
                            qw, _ = winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")
                            mem = int.from_bytes(qw, "little") if isinstance(qw, (bytes, bytearray)) else int(qw)
                            rkey = str(desc or "").strip().lower()
                            if rkey and mem > reg_vram.get(rkey, 0):
                                reg_vram[rkey] = mem
                    except OSError:
                        continue
        except Exception:
            pass

    # 3. PowerShell/CIM Win32_VideoController fallback (fills AMD / Intel / remaining GPUs)
    controllers: list[dict] = []
    if win32_controllers is not None:
        controllers = list(win32_controllers)
    else:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            try:
                r = subprocess.run(
                    [ps, "-NoProfile", "-Command",
                     "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,PNPDeviceID,CurrentHorizontalResolution | ConvertTo-Json -Compress"],
                    capture_output=True, text=True, timeout=6, check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if r.returncode == 0 and r.stdout.strip():
                    data = json.loads(r.stdout.strip())
                    controllers = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
                pass

    for ctrl in controllers:
        if not isinstance(ctrl, dict):
            continue
        name = str(ctrl.get("Name") or "").strip()
        pnp = str(ctrl.get("PNPDeviceID") or "").upper()
        low = name.lower()
        v = ""
        if "VEN_10DE" in pnp or "nvidia" in low:
            v = "cuda"
        elif "VEN_1002" in pnp or "amd" in low or "radeon" in low:
            v = "hip"
        elif "VEN_8086" in pnp or "intel" in low:
            v = "sycl"
        if not v:
            continue
        # Avoid duplicating cards already found by nvidia-smi / strata-device.
        if v == "cuda" and any(g.vendor == "cuda" and g.name.lower() == low for g in gpus):
            continue
        if any(g.vendor == v and g.name.lower() == low for g in gpus):
            continue
        raw_ram = ctrl.get("AdapterRAM") or 0
        try:
            vram = int(raw_ram)
        except (ValueError, TypeError):
            vram = _parse_vram_text(str(raw_ram))
        # WMI AdapterRAM is a 32-bit uint capped at ~4 GiB; prefer 64-bit qwMemorySize when larger.
        reg_mem = reg_vram.get(low, 0)
        if reg_mem > vram:
            vram = reg_mem
        discrete = True
        if v == "sycl":
            discrete = ("arc" in low) or ("b70" in low) or ("b60" in low) or ("b580" in low) or vram >= (4 << 30)
        elif v == "hip":
            discrete = ("radeon(tm) graphics" not in low) and (vram == 0 or vram >= (2 << 30))
        idx = vendor_counts[v]
        vendor_counts[v] += 1
        is_disp = bool(ctrl.get("CurrentHorizontalResolution"))
        gpus.append(DiscoveredGpu(
            vendor=v, index=idx, name=name or f"{v.upper()} GPU {idx}",
            vram_bytes=vram, driver=v, pci_id=pnp, discrete=discrete, is_display=is_disp,
        ))

    return gpus


def _discover_gpus_macos(macos_displays_json: str | None = None) -> list[DiscoveredGpu]:
    """Discovers Apple Metal / discrete GPUs on macOS via system_profiler SPDisplaysDataType."""
    raw = macos_displays_json
    if raw is None and shutil.which("system_profiler"):
        try:
            r = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True, text=True, timeout=8, check=False,
            )
            if r.returncode == 0:
                raw = r.stdout
        except OSError:
            pass
    if not raw:
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    gpus: list[DiscoveredGpu] = []
    counts = {"metal": 0, "hip": 0}
    for item in data.get("SPDisplaysDataType", []) or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("sppci_model") or item.get("_name") or "Apple GPU").strip()
        vendor_str = str(item.get("spdisplays_vendor") or "").lower()
        low = name.lower()
        vram = _parse_vram_text(item.get("spdisplays_vram") or item.get("spdisplays_vram_shared") or "")
        if "apple" in vendor_str or "apple" in low or "metal" in str(item.get("spdisplays_mtlgpufamilysupport") or "").lower():
            idx = counts["metal"]
            counts["metal"] += 1
            gpus.append(DiscoveredGpu(
                vendor="metal", index=idx, name=name, vram_bytes=vram,
                driver="metal", discrete=True,
            ))
        elif "amd" in vendor_str or "radeon" in low:
            idx = counts["hip"]
            counts["hip"] += 1
            gpus.append(DiscoveredGpu(
                vendor="hip", index=idx, name=name, vram_bytes=vram,
                driver="metal", discrete=True,
            ))
    return gpus


def discover_gpus(
    sysfs_drm: Path | str = "/sys/class/drm",
    kfd_nodes: Path | str = "/sys/class/kfd/kfd/topology/nodes",
    nvidia_smi_rows: Sequence[str] | None = None,
    *,
    platform_override: str | None = None,
    strata_device_json: str | None = None,
    win32_controllers: Sequence[dict] | None = None,
    macos_displays_json: str | None = None,
) -> list[DiscoveredGpu]:
    """Discovers AMD (hip), Intel (sycl), NVIDIA (cuda), and Apple (metal) GPUs across OSes."""
    if _is_windows(platform_override):
        return _discover_gpus_windows(
            nvidia_smi_rows=nvidia_smi_rows,
            strata_device_json=strata_device_json,
            win32_controllers=win32_controllers,
        )
    if _is_macos(platform_override):
        return _discover_gpus_macos(macos_displays_json=macos_displays_json)

    drm_root = Path(sysfs_drm)
    kfd_root = Path(kfd_nodes)
    kfd_gpus = _read_kfd_gpu_vram(kfd_root)
    gpus: list[DiscoveredGpu] = []
    vendor_counts = {"hip": 0, "sycl": 0, "cuda": 0}

    if drm_root.is_dir():
        for entry in sorted(drm_root.iterdir()):
            name = entry.name
            if not name.startswith("card") or "-" in name:
                continue
            dev = entry / "device"
            vendor_hex = _read_text(dev / "vendor").lower()
            if vendor_hex not in (PCI_VENDOR_AMD, PCI_VENDOR_INTEL, PCI_VENDOR_NVIDIA):
                continue
            pci_id = _read_text(dev / "device").lower()
            driver = ""
            try:
                driver = (dev / "driver").resolve().name
            except OSError:
                driver = ""

            if vendor_hex == PCI_VENDOR_AMD:
                vram = _read_int(dev / "mem_info_vram_total")
                idx = vendor_counts["hip"]
                vendor_counts["hip"] += 1
                kfd_name = kfd_gpus[idx][0] if idx < len(kfd_gpus) else ""
                if vram == 0 and idx < len(kfd_gpus):
                    vram = kfd_gpus[idx][1]
                # Integrated Radeon GPUs typically expose < 2 GiB dedicated VRAM in mem_info_vram_total.
                discrete = vram == 0 or vram >= (2 << 30)
                gpus.append(DiscoveredGpu(
                    vendor="hip",
                    index=idx,
                    name=kfd_name or f"AMD Radeon ({pci_id or name})",
                    vram_bytes=vram,
                    driver=driver or "amdgpu",
                    pci_id=pci_id,
                    drm_card=name,
                    discrete=discrete,
                ))
            elif vendor_hex == PCI_VENDOR_INTEL:
                vram = _read_int(dev / "mem_info_vram_total") or _read_int(dev / "lmem_total_bytes")
                discrete = any(pci_id.startswith(p) for p in INTEL_DISCRETE_PREFIXES) or vram >= (4 << 30)
                idx = vendor_counts["sycl"]
                vendor_counts["sycl"] += 1
                label = "Intel Arc Battlemage" if pci_id.startswith("0xe2") else (
                    "Intel Arc Alchemist" if pci_id.startswith("0x56") else "Intel Graphics"
                )
                gpus.append(DiscoveredGpu(
                    vendor="sycl",
                    index=idx,
                    name=f"{label} [{pci_id}]" if pci_id else label,
                    vram_bytes=vram,
                    driver=driver or "xe",
                    pci_id=pci_id,
                    drm_card=name,
                    discrete=discrete,
                ))
            elif vendor_hex == PCI_VENDOR_NVIDIA:
                idx = vendor_counts["cuda"]
                vendor_counts["cuda"] += 1
                gpus.append(DiscoveredGpu(
                    vendor="cuda",
                    index=idx,
                    name=f"NVIDIA GPU [{pci_id}]" if pci_id else f"NVIDIA GPU {idx}",
                    vram_bytes=0,
                    driver=driver or "nvidia",
                    pci_id=pci_id,
                    drm_card=name,
                    discrete=True,
                ))

    # Enrich NVIDIA GPUs via nvidia-smi when available (or injected rows in tests).
    nv_rows: list[str] = []
    if nvidia_smi_rows is not None:
        nv_rows = list(nvidia_smi_rows)
    elif any(g.vendor == "cuda" for g in gpus) and shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if r.returncode == 0:
                nv_rows = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        except OSError:
            pass
    for row in nv_rows:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            n_idx = int(parts[0])
            n_vram = int(float(parts[2])) * (1024 * 1024)
        except ValueError:
            continue
        matched = False
        for g in gpus:
            if g.vendor == "cuda" and g.index == n_idx:
                g.name = parts[1]
                g.vram_bytes = n_vram
                matched = True
                break
        if not matched:
            gpus.append(DiscoveredGpu(
                vendor="cuda", index=n_idx, name=parts[1], vram_bytes=n_vram,
                driver="nvidia", discrete=True,
            ))

    return gpus


def _load_profile_scores(profile_path: Path | None) -> tuple[dict[str, float], dict[str, int]]:
    """Returns (vendor_or_id -> T(4)_ms, vendor_or_id -> recommended_slots) from franken-hw-profile.json."""
    scores: dict[str, float] = {}
    slots: dict[str, int] = {}
    if profile_path is None or not profile_path.is_file():
        return scores, slots
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return scores, slots
    for g in data.get("gpus", []):
        vendor = str(g.get("vendor", "")).lower()
        gid = str(g.get("id", ""))
        a = float(g.get("a_ipc_ms", 0.0))
        b = float(g.get("b_per_expert_ms", 0.0))
        t4 = a + 4.0 * b
        rec_slots = int(g.get("recommended_slots", 0))
        if t4 > 0.0:
            if vendor:
                scores[vendor] = min(scores.get(vendor, 1e9), t4)
            if gid:
                scores[gid] = t4
        if rec_slots > 0:
            if vendor:
                slots[vendor] = max(slots.get(vendor, 0), rec_slots)
            if gid:
                slots[gid] = rec_slots
    return scores, slots


def select_tier_plan(
    gpus: Sequence[DiscoveredGpu],
    profile_path: Path | None = None,
    preferred_primary: str | None = None,
    shm_prefix: str = "/franken",
    agent_slots_override: int = 0,
    cost_model: str = "on",
    adapt_swaps: int | None = None,
    deadline_ms: float | None = None,
    include_cpu_fallback: bool = False,
) -> LaunchPlan:
    """Deterministically selects Primary GPU and ordered foreign-vendor Agent tiers."""
    discrete = [g for g in gpus if g.discrete]
    candidates = discrete if discrete else list(gpus)
    if not candidates:
        agents: list[AgentLaunchSpec] = []
        if include_cpu_fallback:
            agents.append(AgentLaunchSpec(
                vendor="cpu", device_index=0, shm_name=f"{shm_prefix}_cpu0",
                slots=agent_slots_override, device_name="CPU Conformance Agent",
            ))
        return LaunchPlan(primary=None, agents=agents, profile_path=profile_path,
                          cost_model=cost_model, adapt_swaps=adapt_swaps, deadline_ms=deadline_ms)

    prof_t4, prof_slots = _load_profile_scores(profile_path)
    vendor_rank = {"cuda": 0, "hip": 1, "metal": 2, "sycl": 3}
    # Only rank by profiled T(4) when every candidate vendor has a measured latency;
    # agent-only profiles leave primary:0 at 0.0 ms and must not demote the primary GPU.
    use_prof_t4 = bool(candidates) and all(g.vendor in prof_t4 for g in candidates)

    def sort_key(g: DiscoveredGpu):
        # Lower key = better Primary candidate.
        pref = 0 if (preferred_primary and g.vendor == preferred_primary.lower()) else 1
        if use_prof_t4:
            return (pref, 0, prof_t4[g.vendor], -g.vram_bytes, g.index)
        return (pref, 1, vendor_rank.get(g.vendor, 9), -g.vram_bytes, g.index)

    ranked = sorted(candidates, key=sort_key)
    primary = ranked[0]
    agents = []
    for i, ag in enumerate(ranked[1:]):
        shm = f"{shm_prefix}_{ag.vendor}{i}"
        slots = agent_slots_override if agent_slots_override > 0 else 0
        # If profile gave a recommended slot cap and caller didn't override, leave 0 so
        # primary assigns all remaining unclaimed experts up to agent HELLO slot_count.
        agents.append(AgentLaunchSpec(
            vendor=ag.vendor,
            device_index=ag.index,
            shm_name=shm,
            slots=slots,
            device_name=ag.name,
        ))
    return LaunchPlan(
        primary=primary,
        agents=agents,
        profile_path=profile_path if (profile_path and profile_path.is_file()) else None,
        cost_model=cost_model,
        adapt_swaps=adapt_swaps,
        deadline_ms=deadline_ms,
    )


def _therock_env(repo_root: Path) -> dict[str, str]:
    """Adds .venv TheRock ROCm library directories to LD_LIBRARY_PATH when present."""
    env = dict(os.environ)
    venv = repo_root / ".venv"
    rocm_sdk = venv / "bin" / "rocm-sdk"
    if not rocm_sdk.is_file():
        return env
    try:
        root = Path(subprocess.check_output([str(rocm_sdk), "path", "--root"], text=True, timeout=5).strip())
    except (OSError, subprocess.SubprocessError):
        return env
    lib_dirs = [str(root / "lib")]
    for sp in venv.glob("lib/python*/site-packages"):
        for pkg in sorted(sp.glob("_rocm_sdk_libraries_*")):
            ld = pkg / "lib"
            if ld.is_dir():
                lib_dirs.append(str(ld))
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    return env


def detect_engine_family(engine: str, passthrough: Sequence[str]) -> str:
    """Resolves --engine auto|flash-next|q4-lite|ling32|inkling|q36|hy4 into a concrete engine family."""
    e = (engine or "auto").strip().lower()
    if e in ("flash-next", "q4-lite", "ling32", "inkling", "q36", "hy4"):
        return e
    model_arg = _extract_flag(passthrough, "--model") or _extract_flag(passthrough, "--native") or ""
    pack_arg = _extract_flag(passthrough, "--pack") or ""
    if not pack_arg:
        low = Path(model_arg).name.lower()
        for family, names in (("inkling", ("inkling",)), ("ling32", ("ling",)),
                              ("hy4", ("hy4",)), ("q36", ("qwen3.6", "qwen36", "ornith"))):
            if any(name in low for name in names):
                return family
        if low.endswith(".strata"):
            return "q4-lite"
    if _extract_flag(passthrough, "--ple-gguf") or _extract_flag(passthrough, "--strata-experts"):
        return "q4-lite"
    return "flash-next"


def resolve_binary(
    name: str,
    bundle_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    *,
    engine: str = "flash-next",
    platform_override: str | None = None,
) -> tuple[Path | None, dict[str, str]]:
    """Resolves an engine/agent binary from a boxed bundle first, then local build trees."""
    is_win = _is_windows(platform_override)
    names = [_exe_name(name, platform_override)]
    if is_win and names[0] != name:
        names.append(name)

    search_dirs: list[Path] = []
    if bundle_dir is not None:
        search_dirs.extend([bundle_dir, bundle_dir / "hip", bundle_dir / "sycl", bundle_dir / "cuda", bundle_dir / "bin"])
    if engine == "q4-lite":
        search_dirs.extend([
            repo_root / "build-hip-q4lite",
            repo_root / "build-sycl-q4lite",
            repo_root / "build-cuda-q4lite",
            repo_root / "build-q4lite",
        ])
    elif engine == "ling32":
        search_dirs.extend([
            repo_root / "build-ling32-hip",
            repo_root / "build-ling32-sycl",
            repo_root / "build-ling32-cuda",
            repo_root / "build-ling32",
        ])
    elif engine == "inkling":
        search_dirs.extend([
            repo_root / "build-inkling-hip",
            repo_root / "build-inkling-sycl",
            repo_root / "build-inkling-cuda",
            repo_root / "build-hip-franken" / "src" / "inkling2",
        ])
    elif engine == "hy4":
        search_dirs.extend([
            repo_root / "build-hy4-hip",
            repo_root / "build-hy4-sycl",
            repo_root / "build-hy4-cuda",
        ])
    search_dirs.extend([
        repo_root / "build-hip-franken",
        repo_root / "build-sycl-franken",
        repo_root / "build-hip",
        repo_root / "build-cuda",
        repo_root / "build",
        repo_root / "engine",
    ])
    for d in search_dirs:
        for cand_name in names:
            cand = d / cand_name
            if not cand.is_file():
                continue
            if not is_win and not os.access(cand, os.X_OK):
                continue
            # Boxed bundle binaries carry RUNPATH $ORIGIN; source builds use .venv TheRock libs.
            in_bundle = bundle_dir is not None and (bundle_dir == d or bundle_dir in d.parents)
            env = dict(os.environ) if (in_bundle or is_win) else _therock_env(repo_root)
            return cand, env
    return None, dict(os.environ)


SINGLE_FILE_ENGINES = ("ling32", "inkling", "q36", "hy4")


def agent_binary_name(engine: str, vendor: str) -> str:
    family = f"{engine}-" if engine in SINGLE_FILE_ENGINES else ""
    return f"franken-agent-{family}{vendor}"


def build_agent_command(
    spec: AgentLaunchSpec,
    pack_dir: str,
    native_gguf: str | None = None,
    wait_ms: int = 180000,
    bundle_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    docker_container_name: str | None = None,
    *,
    engine: str = "flash-next",
    platform_override: str | None = None,
) -> tuple[list[str], dict[str, str], bool]:
    """Builds the argv, env, and is_docker flag for one agent subprocess."""
    is_win = _is_windows(platform_override)
    is_mac = _is_macos(platform_override)
    base_exe = agent_binary_name(engine, spec.vendor)
    exe_name = _exe_name(base_exe, platform_override)
    binary = spec.binary
    env = dict(os.environ)
    if binary is None:
        binary, resolved_env = resolve_binary(
            base_exe, bundle_dir=bundle_dir, repo_root=repo_root,
            engine=engine, platform_override=platform_override,
        )
        env.update(resolved_env)
    if spec.env:
        env.update(spec.env)

    # Native SYCL binary works directly when bundled with its SYCL runtime libs
    # (libsycl.so* / sycl*.dll in same folder), otherwise fall back to Docker on Linux only.
    use_docker = spec.use_docker and not is_win and not is_mac
    if spec.vendor == "sycl" and not use_docker and not is_win and not is_mac:
        if binary is None:
            use_docker = True
        else:
            has_sycl_rt = (
                any(binary.parent.glob("libsycl.so*"))
                or any(binary.parent.glob("sycl*.dll"))
                or bool(shutil.which("icpx"))
            )
            if not has_sycl_rt:
                use_docker = True

    if engine in SINGLE_FILE_ENGINES:
        agent_args = ["--shm", spec.shm_name, "--model", pack_dir, "--wait-ms", str(wait_ms)]
    else:
        agent_args = ["--shm", spec.shm_name, "--pack", pack_dir, "--wait-ms", str(wait_ms)]
        if native_gguf:
            agent_args.extend(["--native", native_gguf])
    if spec.slots > 0:
        agent_args.extend(["--slots", str(spec.slots)])
    if spec.vendor in ("hip", "cuda") or (engine == "hy4" and spec.vendor == "sycl"):
        agent_args.extend(["--device", str(spec.device_index)])
    elif is_win and spec.vendor == "sycl":
        # This worker uses the default SYCL queue and has no --device option.
        env.setdefault("ONEAPI_DEVICE_SELECTOR", f"level_zero:{spec.device_index}")

    if use_docker:
        cname = docker_container_name or f"franken_agent_{os.getpid()}_{spec.shm_name.lstrip('/')}"
        mounts: list[tuple[str, str, bool]] = [(str(repo_root), "/src", False)]
        pack_parent = str(Path(pack_dir).resolve().parent)
        mounts.append((pack_parent, pack_parent, True))
        if native_gguf:
            gguf_parent = str(Path(native_gguf).resolve().parent)
            if not any(gguf_parent == m[0] or gguf_parent.startswith(m[0].rstrip("/") + "/") for m in mounts):
                mounts.append((gguf_parent, gguf_parent, True))
        if binary is not None:
            try:
                rel = binary.resolve().relative_to(repo_root.resolve())
                container_bin = f"/src/{rel.as_posix()}"
            except ValueError:
                mounts.append((str(binary.parent), "/agent_bin", True))
                container_bin = f"/agent_bin/{binary.name}"
        else:
            default_dir = "build-hy4-sycl" if engine == "hy4" else "build-ling32-sycl" if engine == "ling32" else (
                "build-sycl-q4lite" if engine == "q4-lite" else "build-sycl-franken"
            )
            container_bin = f"/src/{default_dir}/{exe_name}"

        cmd = ["docker", "run", "--rm", "--name", cname, "--device", "/dev/dri", "-v", "/dev/shm:/dev/shm"]
        for host_p, cont_p, ro in mounts:
            cmd.extend(["-v", f"{host_p}:{cont_p}{':ro' if ro else ''}"])
        quoted = " ".join(subprocess.list2cmdline([a]) if " " in a else a for a in [container_bin, *agent_args])
        cmd.extend([spec.docker_image, quoted])
        return cmd, dict(os.environ), True

    if binary is None:
        raise FileNotFoundError(f"cannot find {exe_name} (checked bundle and build directories)")
    return [str(binary), *agent_args], env, False


def build_primary_franken_args(plan: LaunchPlan) -> list[str]:
    """Builds the --franken-* CLI flags appended to the primary `strata` command."""
    args: list[str] = []
    for ag in plan.agents:
        val = f"{ag.shm_name},slots={ag.slots}" if ag.slots > 0 else ag.shm_name
        args.extend(["--franken-agent", val])
    if plan.agents:
        args.extend(["--franken-cost-model", plan.cost_model])
        if plan.profile_path is not None:
            args.extend(["--franken-profile", str(plan.profile_path)])
        if plan.adapt_swaps is not None:
            args.extend(["--franken-adapt-swaps", str(plan.adapt_swaps)])
        if plan.deadline_ms is not None and plan.deadline_ms > 0:
            args.extend(["--franken-deadline-ms", f"{plan.deadline_ms:g}"])
    return args


def cleanup_shm_paths(
    shm_names: Iterable[str],
    shm_dir: Path | str | None = None,
    *,
    platform_override: str | None = None,
) -> list[Path]:
    """Unlinks leftover POSIX /dev/shm files on Linux (no-op on Windows / macOS unless shm_dir given)."""
    if shm_dir is None:
        if _is_windows(platform_override) or _is_macos(platform_override):
            return []
        root = Path("/dev/shm")
    else:
        if _is_windows(platform_override) and str(shm_dir) == "/dev/shm":
            return []
        root = Path(shm_dir)
    if not root.is_dir():
        return []
    removed: list[Path] = []
    for raw in shm_names:
        clean = raw.lstrip("/")
        if not clean or "/" in clean:
            continue
        p = root / clean
        try:
            if p.exists() or p.is_symlink():
                p.unlink()
                removed.append(p)
        except OSError:
            pass
    return removed


class AgentSupervisor:
    """Spawns and supervises 1..N FrankenStrata agent subprocesses with guaranteed teardown."""

    def __init__(
        self,
        specs: Sequence[AgentLaunchSpec],
        pack_dir: str,
        native_gguf: str | None = None,
        bundle_dir: Path | None = None,
        repo_root: Path = REPO_ROOT,
        shm_dir: Path | str | None = None,
        wait_ms: int = 180000,
        log_dir: Path | None = None,
        engine: str = "flash-next",
        platform_override: str | None = None,
    ) -> None:
        self.specs = list(specs)
        self.pack_dir = pack_dir
        self.native_gguf = native_gguf
        self.bundle_dir = bundle_dir
        self.repo_root = repo_root
        self.shm_dir = Path(shm_dir) if shm_dir is not None else None
        self.wait_ms = wait_ms
        self.log_dir = log_dir
        self.engine = engine
        self.platform_override = platform_override
        self._procs: list[tuple[AgentLaunchSpec, subprocess.Popen, str | None, object | None]] = []

    def start(self) -> None:
        is_win = _is_windows(self.platform_override)
        for i, spec in enumerate(self.specs):
            cname = f"franken_agent_{os.getpid()}_{i}_{spec.vendor}"
            cmd, env, is_docker = build_agent_command(
                spec,
                pack_dir=self.pack_dir,
                native_gguf=self.native_gguf,
                wait_ms=self.wait_ms,
                bundle_dir=self.bundle_dir,
                repo_root=self.repo_root,
                docker_container_name=cname,
                engine=self.engine,
                platform_override=self.platform_override,
            )
            log_fh = None
            stderr_dst = sys.stderr
            if self.log_dir is not None:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                log_fh = (self.log_dir / f"franken-agent-{spec.vendor}-{i}.log").open("w", encoding="utf-8")
                stderr_dst = log_fh
            popen_kw: dict = {
                "env": env,
                "stdout": subprocess.DEVNULL,
                "stderr": stderr_dst,
            }
            if is_win:
                popen_kw["creationflags"] = (
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
            else:
                popen_kw["start_new_session"] = True
            try:
                proc = subprocess.Popen(cmd, **popen_kw)
            except OSError:
                if log_fh is not None:
                    log_fh.close()
                self.stop(grace_s=0.0)
                raise
            self._procs.append((spec, proc, cname if is_docker else None, log_fh))

    def startup_error(self) -> str | None:
        """Report workers that exited before the primary became ready, including loader failures."""
        for spec, proc, _, fh in self._procs:
            code = proc.poll()
            if code is None:
                continue
            message = f"Franken {spec.vendor} worker {spec.shm_name} exited before engine READY: exit code {code}"
            if _is_windows(self.platform_override):
                message += f" (0x{code & 0xffffffff:08x})"
                if code & 0xffffffff == 0xc0000135:
                    message += "; a required DLL was not found: check the worker PATH/runtime directories"
            if fh is not None:
                message += f"; worker log: {fh.name}"
                try:
                    with open(fh.name, "rb") as source:
                        source.seek(0, os.SEEK_END)
                        source.seek(max(0, source.tell() - 8192))
                        tail = source.read().decode("utf-8", errors="replace")
                    message += "\n" + "\n".join(tail.splitlines()[-12:])
                except OSError:
                    pass
            return message
        return None

    def stop(self, grace_s: float = 3.0) -> None:
        is_win = _is_windows(self.platform_override)
        deadline = time.monotonic() + grace_s
        for _, proc, _, _ in self._procs:
            rem = max(0.05, deadline - time.monotonic())
            if proc.poll() is None:
                try:
                    proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    pass

        for _, proc, cname, _ in self._procs:
            if proc.poll() is None:
                if is_win or not hasattr(os, "killpg"):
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
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    if cname:
                        subprocess.run(["docker", "rm", "-f", cname],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                    if is_win or not hasattr(os, "killpg"):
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

        for _, _, _, fh in self._procs:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
        self._procs.clear()
        cleanup_shm_paths(
            [s.shm_name for s in self.specs],
            shm_dir=self.shm_dir,
            platform_override=self.platform_override,
        )

    def __enter__(self) -> "AgentSupervisor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def run_hardware_profiler(
    plan: LaunchPlan,
    pack_dir: str,
    native_gguf: str | None,
    out_path: Path,
    bundle_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    quiet_stdout: bool = False,
    engine: str = "flash-next",
) -> int:
    """Runs franken-profile against the planned agents and writes franken-hw-profile.json."""
    prof_bin, prof_env = resolve_binary("franken-profile", bundle_dir=bundle_dir, repo_root=repo_root)
    if prof_bin is None:
        print("franken-strata: cannot find franken-profile binary", file=sys.stderr)
        return 1

    probe_specs = [
        AgentLaunchSpec(
            vendor=ag.vendor,
            device_index=ag.device_index,
            shm_name=f"/franken_prof_{os.getpid()}_{i}",
            slots=ag.slots,
            device_name=ag.device_name,
            use_docker=ag.use_docker,
            docker_image=ag.docker_image,
            binary=ag.binary,
        )
        for i, ag in enumerate(plan.agents)
    ]

    cmd = [str(prof_bin), "--pack", pack_dir, "--out", str(out_path)]
    if native_gguf:
        cmd.extend(["--native", native_gguf])
    if plan.primary is not None:
        cmd.extend([
            "--primary-vendor", plan.primary.vendor.upper(),
            "--primary-name", plan.primary.name,
            "--primary-vram-gib", f"{plan.primary.vram_bytes / (1024**3):.2f}",
        ])
    for ps in probe_specs:
        cmd.extend(["--agent", ps.shm_name])

    with AgentSupervisor(probe_specs, pack_dir=pack_dir, native_gguf=native_gguf,
                         bundle_dir=bundle_dir, repo_root=repo_root, engine=engine):
        res = subprocess.run(
            cmd,
            env=prof_env,
            stdout=sys.stderr if quiet_stdout else None,
            check=False,
        )
        return res.returncode


def normalize_cli_argv(argv: Sequence[str]) -> list[str]:
    """Normalizes friendly subcommand aliases (e.g. `serve ...` -> `--serve-http ...`)."""
    args = list(argv)
    if args and args[0] == "serve":
        args = ["--serve-http", *args[1:]]
    return args


def _strip_separator(argv: Sequence[str]) -> list[str]:
    """Removes the first standalone '--' separator while preserving surrounding flags."""
    out = list(argv)
    try:
        out.remove("--")
    except ValueError:
        pass
    return out


def _resolve_server_python(repo_root: Path = REPO_ROOT) -> str:
    """Picks a Python interpreter able to run terminal/serve/server.py (needs jinja2)."""
    if importlib.util.find_spec("jinja2") is not None:
        return sys.executable
    for cand in (
        repo_root / ".venv" / "bin" / "python",
        repo_root / "terminal" / ".venv" / "bin" / "python",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return sys.executable


def build_serve_http_config(
    *,
    pack_dir: str,
    engine_args: Sequence[str],
    launcher_flags: Sequence[str] = (),
    wrapper_exe: Path | None = None,
    tokenizer_dir: str | Path | None = None,
    model_name: str | None = None,
    backend: str = "hip",
    host: str = "127.0.0.1",
    cwd: Path | str | None = None,
    log_path: Path | str | None = None,
) -> dict:
    """Builds a Strata serve config JSON that invokes franken_launch.py in stdout-clean --serve mode."""
    pack_path = Path(pack_dir)
    resolved_tok = Path(tokenizer_dir) if tokenizer_dir else (pack_path / "tokenizer")
    resolved_model = (model_name or "").strip() or pack_path.name or "frankenstrata"
    clean_engine = [a for a in engine_args if a != "--serve"]
    wrapper_args = [*launcher_flags, "--", *clean_engine] if launcher_flags else list(clean_engine)
    exe_path = wrapper_exe if wrapper_exe is not None else Path(__file__).resolve()
    cfg = {
        "exe": str(exe_path),
        "args": wrapper_args,
        "cwd": str(cwd if cwd is not None else Path.cwd()),
        "tokenizer": str(resolved_tok),
        "model_name": resolved_model,
        "backend": backend or "hip",
        "host": host,
    }
    if log_path is not None:
        cfg["log"] = str(log_path)
    return cfg


def build_serve_http_command(
    *,
    config_path: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    api_key: str | None = None,
    no_api_key: bool = False,
    server_script: Path | None = None,
    server_python: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Builds the argv to launch terminal/serve/server.py for --serve-http."""
    srv = server_script if server_script is not None else (repo_root / "terminal" / "serve" / "server.py")
    py = server_python if server_python is not None else _resolve_server_python(repo_root)
    cmd = [
        py,
        str(srv),
        "--engine", "strata",
        "--config", str(config_path),
        "--host", host,
        "--port", str(port),
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])
    elif no_api_key:
        cmd.append("--no-api-key")
    return cmd


def _collect_wrapper_launcher_flags(ns: argparse.Namespace) -> list[str]:
    """Collects launcher flags that should be forwarded to the inner pass-through wrapper."""
    flags: list[str] = []
    if ns.bundle_dir is not None:
        flags.extend(["--bundle-dir", str(ns.bundle_dir.resolve())])
    if getattr(ns, "engine", "auto") and ns.engine != "auto":
        flags.extend(["--engine", ns.engine])
    if ns.primary_bin is not None:
        flags.extend(["--primary-bin", str(ns.primary_bin.resolve())])
    if ns.primary_vendor is not None:
        flags.extend(["--primary-vendor", ns.primary_vendor])
    if ns.agents and ns.agents != "auto":
        flags.extend(["--agents", ns.agents])
    if ns.agent_slots > 0:
        flags.extend(["--agent-slots", str(ns.agent_slots)])
    if ns.docker_sycl:
        flags.append("--docker-sycl")
    if ns.docker_image and ns.docker_image != "strata-sycl-dev:latest":
        flags.extend(["--docker-image", ns.docker_image])
    if getattr(ns, "profile", False):
        flags.append("--profile")
    if ns.hw_profile is not None and (ns.hw_profile.is_file() or getattr(ns, "profile", False)):
        flags.extend(["--hw-profile", str(ns.hw_profile.resolve())])
    if ns.cost_model:
        flags.extend(["--cost-model", ns.cost_model])
    if ns.adapt_swaps is not None:
        flags.extend(["--adapt-swaps", str(ns.adapt_swaps)])
    if ns.deadline_ms is not None:
        flags.extend(["--deadline-ms", f"{ns.deadline_ms:g}"])
    return flags


def run_serve_http(
    ns: argparse.Namespace,
    plan: LaunchPlan,
    engine_args: Sequence[str],
    pack_dir: str,
    repo_root: Path = REPO_ROOT,
) -> int:
    """Generates a serve config JSON and runs terminal/serve/server.py with clean teardown."""
    server_script = repo_root / "terminal" / "serve" / "server.py"
    if not server_script.is_file():
        print(f"franken-strata: cannot find HTTP server script at {server_script}", file=sys.stderr)
        return 1

    wrapper_flags = _collect_wrapper_launcher_flags(ns)
    backend = plan.primary.vendor if plan.primary is not None else (ns.primary_vendor or "hip")
    cfg = build_serve_http_config(
        pack_dir=pack_dir,
        engine_args=engine_args,
        launcher_flags=wrapper_flags,
        tokenizer_dir=ns.tokenizer,
        model_name=ns.model_name,
        backend=backend,
        host=ns.host,
        cwd=Path.cwd(),
        log_path=ns.log_file,
    )

    temp_cfg_path: Path | None = None
    if ns.config_out is not None:
        cfg_path = ns.config_out.resolve()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    else:
        fd, raw = tempfile.mkstemp(prefix="franken-serve-", suffix=".json")
        os.close(fd)
        temp_cfg_path = Path(raw)
        temp_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        cfg_path = temp_cfg_path

    cmd = build_serve_http_command(
        config_path=cfg_path,
        host=ns.host,
        port=ns.port,
        api_key=ns.api_key,
        no_api_key=ns.no_api_key,
        server_script=server_script,
        repo_root=repo_root,
    )

    server_proc: subprocess.Popen | None = None

    def _forward_signal(signum, _frame):
        if server_proc is not None and server_proc.poll() is None:
            try:
                server_proc.send_signal(signum)
            except OSError:
                pass

    prev_int = signal.signal(signal.SIGINT, _forward_signal)
    prev_term = signal.signal(signal.SIGTERM, _forward_signal)
    try:
        server_proc = subprocess.Popen(cmd, cwd=str(repo_root))
        return server_proc.wait()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if temp_cfg_path is not None:
            try:
                temp_cfg_path.unlink(missing_ok=True)
            except OSError:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="franken-strata",
        description="Unified mixed-hardware launcher for FrankenStrata (AMD HIP + Intel SYCL + NVIDIA CUDA + CPU).",
        allow_abbrev=False,
    )
    ap.add_argument("--bundle-dir", type=Path, default=None, help="Boxed FrankenStrata bundle directory")
    ap.add_argument("--engine", choices=("auto", "flash-next", "q4-lite", "ling32", "inkling", "q36", "hy4"), default="auto",
                    help="Target Strata engine family (default: auto)")
    ap.add_argument("--primary-bin", type=Path, default=None, help="Override path to primary engine executable")
    ap.add_argument("--primary-vendor", choices=("hip", "cuda", "sycl", "metal"), default=None,
                    help="Prefer this GPU vendor as Primary")
    ap.add_argument("--agents", default="auto",
                    help="Comma-separated agent vendors (e.g. 'sycl', 'cpu', 'none') or 'auto' (default)")
    ap.add_argument("--agent-slots", type=int, default=0, help="Cap slots per agent (0 = auto)")
    ap.add_argument("--docker-sycl", action="store_true", help="Force Docker strata-sycl-dev:latest for SYCL agents")
    ap.add_argument("--docker-image", default="strata-sycl-dev:latest", help="Docker image for SYCL fallback")
    ap.add_argument("--hw-profile", type=Path, default=Path("franken-hw-profile.json"),
                    help="Path to franken-hw-profile.json")
    ap.add_argument("--profile", action="store_true",
                    help="Run franken-profile first if --hw-profile does not exist")
    ap.add_argument("--reprofile", action="store_true", help="Force re-running franken-profile before launch")
    ap.add_argument("--profile-only", action="store_true", help="Run franken-profile and exit")
    ap.add_argument("--cost-model", choices=("on", "off"), default="on",
                    help="Online latency cost-model dispatch gating (default: on)")
    ap.add_argument("--adapt-swaps", type=int, default=None, help="Override --franken-adapt-swaps N")
    ap.add_argument("--deadline-ms", type=float, default=None, help="Override --franken-deadline-ms MS")
    ap.add_argument("--serve-http", action="store_true",
                    help="Start Strata's OpenAI/Anthropic HTTP API server backed by FrankenStrata")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address for --serve-http (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP port for --serve-http (default: 8080)")
    ap.add_argument("--model-name", default=None, help="Model ID exposed on /v1/models for --serve-http")
    ap.add_argument("--api-key", default=None, help="Optional API key required on /v1/* for --serve-http")
    ap.add_argument("--no-api-key", action="store_true", help="Serve without an API key for --serve-http")
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="Tokenizer directory override for --serve-http (default: <pack>/tokenizer)")
    ap.add_argument("--config-out", type=Path, default=None,
                    help="Optional path to save the generated --serve-http config JSON")
    ap.add_argument("--log-file", type=Path, default=None,
                    help="Optional engine stderr log file path for --serve-http")
    ap.add_argument("--plan", action="store_true", help="Print discovered GPUs and launch plan without running")
    ap.add_argument("--json", action="store_true", help="Output --plan as JSON")
    return ap


def _extract_flag(argv: Sequence[str], flag: str) -> str | None:
    for i in range(len(argv) - 1):
        if argv[i] == flag:
            return argv[i + 1]
    return None


def main(argv: Sequence[str] | None = None) -> int:
    raw_in = list(sys.argv[1:] if argv is None else argv)
    if raw_in and raw_in[0] == "serve-multi":
        from franken.launcher.franken_router import main as router_main
        return router_main(raw_in[1:])
    if raw_in and raw_in[0] == "app":
        from franken.app.studio import main as studio_main
        return studio_main(raw_in[1:])

    ap = build_arg_parser()
    raw_argv = normalize_cli_argv(raw_in)
    ns, passthrough = ap.parse_known_args(raw_argv)
    passthrough = _strip_separator(passthrough)

    gpus = discover_gpus()
    engine_family = detect_engine_family(ns.engine, passthrough)
    shm_prefix = f"/fk_{os.getpid() % 100000}"
    plan = select_tier_plan(
        gpus,
        profile_path=ns.hw_profile if ns.hw_profile.is_file() else None,
        preferred_primary=ns.primary_vendor,
        shm_prefix=shm_prefix,
        agent_slots_override=ns.agent_slots,
        cost_model=ns.cost_model,
        adapt_swaps=ns.adapt_swaps,
        deadline_ms=ns.deadline_ms,
    )

    # Apply explicit --agents override (e.g. --agents sycl, --agents cpu, --agents none).
    if ns.agents.lower() == "none":
        plan.agents = []
    elif ns.agents.lower() != "auto":
        plan.agents = []
        for idx, raw_v in enumerate(ns.agents.split(",")):
            v = raw_v.strip().lower()
            if not v:
                continue
            plan.agents.append(AgentLaunchSpec(
                vendor=v,
                device_index=0,
                shm_name=f"{shm_prefix}_{v}{idx}",
                slots=ns.agent_slots,
                device_name=f"{v.upper()} agent",
            ))

    for ag in plan.agents:
        if ag.vendor == "sycl":
            ag.use_docker = ns.docker_sycl
            ag.docker_image = ns.docker_image

    if ns.plan:
        payload = {
            "gpus": [g.__dict__ for g in gpus],
            "primary": plan.primary.__dict__ if plan.primary else None,
            "agents": [
                {"vendor": a.vendor, "shm_name": a.shm_name, "slots": a.slots, "device_name": a.device_name}
                for a in plan.agents
            ],
            "hw_profile": str(plan.profile_path) if plan.profile_path else None,
            "franken_args": build_primary_franken_args(plan),
        }
        if ns.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Discovered GPUs ({len(gpus)}):")
            for g in gpus:
                print(f"  - [{g.vendor.upper()}:{g.index}] {g.name} ({g.vram_bytes / (1024**3):.1f} GiB, driver={g.driver})")
            if plan.primary:
                print(f"Primary : [{plan.primary.vendor.upper()}] {plan.primary.name}")
            for i, a in enumerate(plan.agents):
                print(f"Tier {i + 1}  : [{a.vendor.upper()}] {a.device_name} shm={a.shm_name} slots={a.slots or 'auto'}")
            print(f"Flags   : {' '.join(build_primary_franken_args(plan)) or '(solo primary)'}")
        return 0

    pack_dir = _extract_flag(passthrough, "--pack")
    if not pack_dir and engine_family in SINGLE_FILE_ENGINES:
        pack_dir = _extract_flag(passthrough, "--model") or _extract_flag(passthrough, "--native")
    native_gguf = _extract_flag(passthrough, "--native")

    if ns.profile_only and ns.hw_profile.is_file() and not ns.reprofile:
        return 0
    if engine_family in SINGLE_FILE_ENGINES and (ns.reprofile or ns.profile or ns.profile_only):
        if ns.profile_only or ns.reprofile:
            print("franken-profile needs a prepared pack. Use --profile during inference.", file=sys.stderr)
            return 2
        plan.profile_path = ns.hw_profile
    elif (ns.reprofile or ns.profile or ns.profile_only) and (ns.reprofile or not ns.hw_profile.is_file()):
        if not pack_dir:
            print("franken-strata: --profile/--reprofile requires --pack <dir>", file=sys.stderr)
            return 2
        rc = run_hardware_profiler(
            plan,
            pack_dir=pack_dir,
            native_gguf=native_gguf,
            out_path=ns.hw_profile,
            bundle_dir=ns.bundle_dir,
            quiet_stdout=not ns.profile_only, engine=engine_family,
        )
        if rc != 0:
            return rc
        plan.profile_path = ns.hw_profile
        if ns.profile_only:
            return 0

    if ns.serve_http:
        if not pack_dir:
            print("franken-strata: --serve-http requires --pack <dir>", file=sys.stderr)
            return 2
        return run_serve_http(ns, plan, passthrough, pack_dir=pack_dir)

    primary_map = {
        "ling32": "strata-ling32",
        "inkling": "strata-inkling",
        "q36": "strata-q36",
        "hy4": "strata-hy4",
    }
    primary_exe_name = primary_map.get(engine_family, "strata")
    primary_bin = ns.primary_bin
    primary_env = dict(os.environ)
    if primary_bin is None:
        primary_bin, primary_env = resolve_binary(primary_exe_name, bundle_dir=ns.bundle_dir, engine=engine_family)
    if primary_bin is None:
        print(f"franken-strata: cannot find primary '{primary_exe_name}' executable (pass --primary-bin or --bundle-dir)",
              file=sys.stderr)
        return 1

    if plan.agents and not pack_dir:
        req_flag = "--model or --native" if engine_family in SINGLE_FILE_ENGINES else "--pack <dir>"
        print(f"franken-strata: multi-GPU launch requires {req_flag} so agents open the same model",
              file=sys.stderr)
        return 2

    primary_cmd = [str(primary_bin), *passthrough, *build_primary_franken_args(plan)]

    if not plan.agents:
        return subprocess.run(primary_cmd, env=primary_env, check=False).returncode

    primary_proc: subprocess.Popen | None = None

    def _forward_signal(signum, _frame):
        if primary_proc is not None and primary_proc.poll() is None:
            try:
                if _is_windows():
                    primary_proc.terminate()
                else:
                    primary_proc.send_signal(signum)
            except OSError:
                pass

    prev_int = signal.signal(signal.SIGINT, _forward_signal)
    prev_term = signal.signal(signal.SIGTERM, _forward_signal)
    try:
        with AgentSupervisor(
            plan.agents,
            pack_dir=pack_dir or "",
            native_gguf=native_gguf,
            bundle_dir=ns.bundle_dir,
            engine=engine_family,
        ):
            primary_proc = subprocess.Popen(primary_cmd, env=primary_env)
            return primary_proc.wait()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


if __name__ == "__main__":
    raise SystemExit(main())
