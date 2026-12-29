#!/usr/bin/env python3
"""Compiles arbitrary multi-GPU / multi-pool user plans into RAM-governed franken_router configs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from franken.app.catalog import (
    CATALOG_BY_KEY,
    CatalogModel,
    default_config_dir,
    evaluate_model_fit,
    pick_primary_for_model,
)
from franken.launcher.ram_governor import (
    DEFAULT_RAM_LIMIT_PCT,
    clamp_ram_limit_pct,
    compute_pool_budgets,
    system_memory_info,
)


def pool_profile_path(work_root: Path, pool_id: str, model_key: str = "") -> Path:
    """Keep Flash-Next measurements separate from the same pool's other models."""
    model = CATALOG_BY_KEY.get(model_key)
    if model and model.engine == "flash-next":
        pool_id = f"{pool_id}-{model_key}"
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in str(pool_id or "pool")).strip("-") or "pool"
    return Path(work_root) / "profiles" / f"{safe}-hw-profile.json"


def read_profile_summary(path: Path) -> dict[str, Any] | None:
    """Reads concise metadata from an existing `franken-hw-profile.json`, or None if absent/invalid."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        cpu = data.get("cpu") or {}
        gpus = data.get("gpus") or []
        return {
            "path": str(path),
            "timestamp_utc": data.get("timestamp_utc") or "",
            "cpu_ms_base": cpu.get("ms_base"),
            "cpu_ms_per_expert": cpu.get("ms_per_expert"),
            "gpu_count": len(gpus),
            "gpus": [
                {
                    "id": g.get("id"),
                    "vendor": g.get("vendor"),
                    "a_ipc_ms": g.get("a_ipc_ms"),
                    "b_per_expert_ms": g.get("b_per_expert_ms"),
                    "pcie_h2d_gbps": g.get("pcie_h2d_gbps"),
                }
                for g in gpus if isinstance(g, dict)
            ],
        }
    except (OSError, ValueError):
        return None


def _runtime_lib_dirs(extra_lib_dirs: Sequence[str] = ()) -> list[str]:
    """Collects existing runtime DLL / shared-library directories (e.g. Intel oneAPI, ROCm SDK)."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in extra_lib_dirs:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if p.is_dir():
            s = str(p.resolve())
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _ensure_hy4_tokenizer(strata_path: Path, cache_root: Path) -> Path:
    """Exports the lightweight Hy4 tokenizer directory once if missing."""
    tok_dir = cache_root / "models" / "hy4" / "tokenizer"
    if (tok_dir / "vocab.json").is_file() and (tok_dir / "merges.txt").is_file():
        return tok_dir
    tok_dir.mkdir(parents=True, exist_ok=True)
    tool = REPO_ROOT / "terminal" / "tools" / "hy4_tokenizer.py"
    subprocess.run(
        [sys.executable, str(tool), "--strata", str(strata_path), "--out", str(tok_dir)],
        check=True,
        cwd=REPO_ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    return tok_dir


def _ensure_qwen4_main_pack(
    strata_path: Path,
    ple_path: Path,
    variant_name: str,
    cache_root: Path,
) -> tuple[dict[str, Path], list[str]]:
    """Prepares Qwen4's lightweight dense GGUF/pack referencing original .strata experts (no weight copy)."""
    terminal_dir = str(REPO_ROOT / "terminal")
    tools_dir = str(REPO_ROOT / "terminal" / "tools")
    for p in (tools_dir, terminal_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from strata_control import qwen4_family as qwen

    tier = variant_name.split()[0]  # "Ultra", "Balanced", "Compact"
    paths = qwen.main_paths(cache_root / "models" / "qwen4", tier)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    tok_src = strata_path.parent / "tokenizer"
    if tok_src.is_dir():
        qwen.build_hf_dir({name: tok_src / name for name in qwen.HF_DIR_LAYOUT}, paths["hf"])

    env = {**os.environ, "PYTHONUTF8": "1", "Q4S_ROT": "0"}
    if not paths["gguf"].is_file():
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "terminal" / "tools" / "qwen4_strata_to_gguf.py"),
                "--strata", str(strata_path), "--hf-dir", str(paths["hf"]),
                "--ple-gguf", str(ple_path), "--out", str(paths["gguf"]),
            ],
            check=True, cwd=REPO_ROOT, env=env,
        )
    if not (paths["pack"] / "dense.bin").is_file():
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "terminal" / "tools" / "iq_pack.py"),
                "--gguf", str(paths["gguf"]), "--out", str(paths["pack"]), "--compat-bf16",
            ],
            check=True, cwd=REPO_ROOT, env=env,
        )
    if not (paths["pack"] / "native_experts.txt").is_file():
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "terminal" / "tools" / "qwen4_strata_pack_fix.py"),
                str(paths["pack"]), "--q4s", "--strata", str(strata_path),
            ],
            check=True, cwd=REPO_ROOT, env=env,
        )
    if not paths["profile"].is_file():
        qwen.write_main_profile(paths["profile"], strata_path)
    return paths, [tier]


def compile_pools_to_router_config(
    pools: Sequence[dict[str, Any]],
    *,
    gpus: Sequence[dict[str, Any]],
    local_models: dict[str, dict[str, Any]],
    local_engines: dict[str, dict[str, str]],
    ram_limit_pct: int = DEFAULT_RAM_LIMIT_PCT,
    ram_trim_enabled: bool = True,
    ram_hard_cap: bool = True,
    host: str = "127.0.0.1",
    port: int = 8080,
    cache_root: Path | None = None,
    log_dir: Path | None = None,
    extra_lib_dirs: Sequence[str] = (),
    prepare_artifacts: bool = True,
    total_ram_bytes: int | None = None,
    unified_memory: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Compiles user-defined hardware pools into a `franken_router.py` config dict.

    Returns `(router_config, warnings)`. Raises `ValueError` on actionable validation
    errors (e.g. model not downloaded, engine missing, or invalid pool).
    """
    if not pools:
        raise ValueError("Add at least one hardware pool before launching.")

    mem = system_memory_info()
    ram_bytes = int(total_ram_bytes) if total_ram_bytes is not None else (mem["total_bytes"] or (64 * 1024 ** 3))
    is_unified = bool(mem["unified_memory"]) if unified_memory is None else bool(unified_memory)
    pct = clamp_ram_limit_pct(ram_limit_pct)
    budget = compute_pool_budgets(
        ram_bytes,
        pct,
        num_simultaneous_pools=len(pools),
        unified_memory=is_unified,
    )

    gpu_by_id = {str(g["id"]): g for g in gpus}
    work_root = Path(cache_root) if cache_root else default_config_dir()
    logs = Path(log_dir) if log_dir else (work_root / "logs")
    logs.mkdir(parents=True, exist_ok=True)
    lib_dirs = _runtime_lib_dirs(extra_lib_dirs)

    warnings: list[str] = []
    router_models: list[dict[str, Any]] = []
    used_gpus_preload: set[str] = set()

    for idx, pool in enumerate(pools):
        pool_id = str(pool.get("id") or f"pool-{idx + 1}").strip()
        pool_name = str(pool.get("name") or f"Pool {idx + 1}").strip()
        gpu_ids = [str(gid) for gid in (pool.get("gpus") or []) if str(gid) in gpu_by_id]
        if not gpu_ids:
            raise ValueError(f"Pool '{pool_name}' has no assigned GPUs.")
        model_key = str(pool.get("model_key") or "").strip()
        model: CatalogModel | None = CATALOG_BY_KEY.get(model_key)
        if model is None:
            raise ValueError(f"Pool '{pool_name}' has no valid model selected.")

        pool_gpu_objs = [gpu_by_id[gid] for gid in gpu_ids]
        include_cpu = bool(pool.get("include_cpu", False))
        cpu_slots = max(16, int(pool.get("cpu_slots", 128) or 128))
        preferred_primary = str(pool.get("primary_gpu") or "").strip() or None

        fit = evaluate_model_fit(
            model,
            pool_gpu_objs,
            include_cpu=include_cpu,
            ram_budget_gib=budget.per_pool_ram_gib,
            preferred_primary=preferred_primary,
            unified_memory=is_unified,
        )
        if not fit.fits:
            raise ValueError(f"Pool '{pool_name}' ({model.family_title} {model.variant}): {fit.reason}")

        local = local_models.get(model.key)
        if not local or not local.get("downloaded"):
            raise ValueError(
                f"Model '{model.family_title} {model.variant}' in pool '{pool_name}' is not downloaded yet. "
                f"Click Install/Download or add the folder containing its weights."
            )

        primary, workers = pick_primary_for_model(model, pool_gpu_objs, preferred_primary)
        assert primary is not None
        p_vendor = str(primary["vendor"]).lower()
        p_index = int(primary.get("index", 0))

        fam_engines = local_engines.get(model.engine, {})

        model_path = Path(local["path"])
        sidecars = local.get("sidecars") or {}
        ctx = int(pool.get("context") or model.default_context)

        # Build runtime environment with RAM keep headroom and optional runtime library paths.
        env: dict[str, str] = {"STRATA_RAM_KEEP_GIB": str(budget.os_keep_gib)}
        if lib_dirs:
            path_var = "PATH" if sys.platform.startswith("win") else (
                "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            )
            existing = os.environ.get(path_var, "")
            env[path_var] = os.pathsep.join(lib_dirs + ([existing] if existing else []))

        # Assemble Franken agents when pool has > 1 GPU or explicit CPU worker enabled.
        franken_agents: list[dict[str, Any]] = []
        for w_idx, w in enumerate(workers):
            w_vendor = str(w["vendor"]).lower()
            if w_vendor not in model.pool_worker_backends:
                warnings.append(f"Pool '{pool_name}': skipped unsupported {w_vendor.upper()} worker for {model.key}.")
                continue
            w_bin = fam_engines.get(f"agent-{w_vendor}")
            if not w_bin:
                family = "" if model.engine == "flash-next" else f"{model.engine}-"
                raise ValueError(
                    f"Pool '{pool_name}' needs 'franken-agent-{family}{w_vendor}' binary for pooled worker {w['id']}."
                )
            franken_agents.append({
                "vendor": w_vendor,
                "device": int(w.get("index", 0)),
                "slots": 0,
                "shm": f"franken_{model.engine}_{idx}_{w_vendor}{w_idx}",
                "binary": w_bin,
            })
        if include_cpu and "cpu" in model.pool_worker_backends:
            cpu_bin = fam_engines.get("agent-cpu")
            if cpu_bin:
                franken_agents.append({
                    "vendor": "cpu",
                    "device": 0,
                    "slots": cpu_slots,
                    "shm": f"franken_{model.engine}_{idx}_cpu",
                    "binary": cpu_bin,
                })
            elif len(workers) > 0:
                warnings.append(f"Pool '{pool_name}': CPU worker binary not found; using primary CPU fallback instead.")

        mixed_flash = model.engine == "flash-next" and model.format == "gguf" and bool(franken_agents)
        primary_exe = fam_engines.get(f"mixed-{p_vendor}" if mixed_flash else p_vendor)
        if not primary_exe:
            if mixed_flash:
                raise ValueError(f"Pool '{pool_name}' needs a {p_vendor.upper()} Flash-Next engine with --franken-agent support.")
            raise ValueError(
                f"No '{model.engine}' engine binary found for {p_vendor.upper()} in pool '{pool_name}'. "
                f"Add the engine directory in Folders or install the {p_vendor.upper()} engine."
            )

        overlap = bool(set(gpu_ids) & used_gpus_preload)
        preload = not overlap
        if preload:
            used_gpus_preload |= set(gpu_ids)
        else:
            warnings.append(f"Pool '{pool_name}' shares a GPU with an earlier pool and will auto-swap on demand.")

        entry_id = f"{pool_id}-{model.family_id}-{model.variant.split()[0].lower()}".replace("_", "-")
        entry_id = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in entry_id).strip("-")
        log_file = str(logs / f"{entry_id}.log")
        optimize_cm = bool(pool.get("optimize_cost_model", False))
        prof_path = Path(pool["profile_path"]) if pool.get("profile_path") else pool_profile_path(work_root, pool_id, model.key)
        hw_profile_str: str | None = None
        if optimize_cm and mixed_flash and not prof_path.is_file():
            warnings.append(f"Pool '{pool_name}': no Flash-Next hardware profile yet. Learning costs online.")
        elif optimize_cm and franken_agents:
            prof_path.parent.mkdir(parents=True, exist_ok=True)
            hw_profile_str = str(prof_path)

        # Per-engine launch arguments + RAM-governed caps.
        if model.engine == "q4-lite" and model.format == "strata":
            ple_raw = sidecars.get("ple")
            if not ple_raw:
                raise ValueError(f"Pool '{pool_name}': missing Qwen4 PLE GGUF file beside {model_path.name}.")
            if prepare_artifacts:
                paths, (tier,) = _ensure_qwen4_main_pack(model_path, Path(ple_raw), model.variant, work_root)
            else:
                tier = model.variant.split()[0]
                paths = {
                    "pack": work_root / "models" / "qwen4" / "main" / tier.lower() / "pack",
                    "gguf": work_root / "models" / "qwen4" / "main" / tier.lower() / f"{tier}.gguf",
                    "profile": work_root / "models" / "qwen4" / "main" / tier.lower() / "profile.bin",
                }
            terminal_dir = str(REPO_ROOT / "terminal")
            if terminal_dir not in sys.path:
                sys.path.insert(0, terminal_dir)
            from strata_control import qwen4_family as qwen

            engine_args = qwen.main_engine_args(
                paths, Path(ple_raw), ctx=ctx, kv="int8", build=tier, backend=p_vendor,
            )
            engine_args.extend(["--conversation-cache-mib", str(budget.conversation_cache_mib)])
            env["STRATA_QWEN4_ON_MAIN"] = "1"
            tokenizer_path = str(paths["pack"] / "tokenizer")
            extra_cfg: dict[str, Any] = {
                "arch": model.arch,
                "reasoning_effort": "high",
                "drafting": "off",
                "log": log_file,
            }
            if franken_agents:
                extra_cfg["franken"] = {
                    "enabled": True,
                    "pack": str(paths["pack"]),
                    "native": str(paths["gguf"]),
                    "cost_model": "on",
                    "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        elif model.engine == "inkling":
            tok = sidecars.get("exported_tokenizer") or sidecars.get("tokenizer_dir") or str(model_path.parent)
            engine_args = ["--native", str(model_path), "--max-context", str(ctx)]
            tokenizer_path = tok
            extra_cfg = {
                "arch": model.arch,
                "drafting": "off",
                "log": log_file,
            }
            if franken_agents:
                extra_cfg["franken"] = {
                    "enabled": True,
                    "native": str(model_path),
                    "cost_model": "on",
                    "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        elif model.engine == "hy4":
            engram = sidecars.get("engram")
            if model.engram_required and not engram:
                raise ValueError(f"Pool '{pool_name}': missing Hy4 Engram shard beside {model_path.name}.")
            if prepare_artifacts:
                tok_dir = _ensure_hy4_tokenizer(model_path, work_root)
            else:
                tok_dir = work_root / "models" / "hy4" / "tokenizer"
            engine_args = [
                "--model", str(model_path),
                "--gpu", str(p_index),
                "--ctx", str(ctx),
                "--draft", "dfly2",
                "--ram-experts-gb", str(budget.hy4_ram_experts_gb),
            ]
            # On Windows, keep >=4.5 GiB free on a display-driving primary GPU so opening
            # hardware-accelerated browsers/apps never triggers WDDM VRAM->RAM eviction freezes.
            if sys.platform.startswith("win") and primary.get("is_display"):
                p_vram = float(primary.get("vram_gib", 0.0))
                if p_vram >= 16.0:
                    vram_exp_cap = max(4.0, round(p_vram - 12.5, 1))
                    engine_args.extend(["--vram-experts-gb", f"{vram_exp_cap:.1f}"])
            if engram:
                engine_args.extend(["--engram", engram, "--engram-cache-mib", "512"])
            tokenizer_path = str(tok_dir)
            extra_cfg = {
                "arch": model.arch,
                "drafting": "auto",
                "log": log_file,
                "engine_ready_s": 1200,
                "lib_dirs": lib_dirs,
            }
            if franken_agents:
                extra_cfg["franken"] = {
                    "enabled": True,
                    "engine": "hy4",
                    "native": str(model_path),
                    "bundle_dir": str(Path(primary_exe).parent),
                    "cost_model": "on",
                    "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        elif model.engine == "ling32":
            tok = sidecars.get("exported_tokenizer") or sidecars.get("tokenizer_dir")
            if not tok:
                tok_dir = work_root / "models" / "ling32" / "tokenizer"
                if prepare_artifacts and not (tok_dir / "tokenizer.json").is_file():
                    from terminal.tools import ling32_tokenizer

                    ling32_tokenizer.convert_manifest(ling32_tokenizer.read_manifest(model_path), tok_dir)
                tok = str(tok_dir)
            engine_args = [
                "--model", str(model_path),
                "--ctx", str(ctx),
                "--ram-budget-gib", str(budget.ling32_ram_budget_gib),
            ]
            tokenizer_path = tok
            extra_cfg = {"arch": model.arch, "drafting": "off", "log": log_file}
            if franken_agents:
                extra_cfg["franken"] = {
                    "enabled": True,
                    "engine": "ling32",
                    "native": str(model_path),
                    "cost_model": "on",
                    "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        elif mixed_flash or (model.engine == "flash-next" and p_vendor == "sycl" and not franken_agents):
            # The primary and its workers must use the same prepared pack and native shards.
            terminal_dir = REPO_ROOT / "terminal"
            if str(terminal_dir) not in sys.path:
                sys.path.insert(0, str(terminal_dir))
            from strata_cli.launch import adopt

            if not sidecars.get("pack"):
                raise ValueError(f"Pool '{pool_name}': prepare the Strata pack for {model.key} first.")
            pack = Path(sidecars["pack"])
            plan, errors = adopt.plan(
                family=model.install_family, model=model.install_model, model_dir=model_path.parent,
                data_dir=pack.parent.parent, src=terminal_dir, context=ctx, kv=None, model_name=entry_id,
                family_def={"profile": "expert-profile-coder.bin"} if model.install_family == "coder" else {},
                log=Path(log_file), backend=p_vendor, pack_name=pack.name, drafting="off",
            )
            if not plan:
                raise ValueError(f"Pool '{pool_name}': " + " ".join(errors))
            engine_args = plan["args"]
            if Path(engine_args[engine_args.index("--native") + 1]) != model_path:
                raise ValueError(f"Pool '{pool_name}': put each GGUF shard set in its own folder.")
            if "--stream-experts" in engine_args:
                # SYCL pins a host mirror for VRAM misses. Its default can consume other pools' RAM.
                live = compute_pool_budgets(
                    ram_bytes, pct, num_simultaneous_pools=len(pools),
                    os_baseline_bytes=mem["used_bytes"], unified_memory=is_unified,
                )
                cap = min(budget.flash_next_resident_gib, live.flash_next_resident_gib) * 1024
                requested = os.environ.get("STRATA_MIRROR_MIB", "")
                if requested.isdecimal():
                    cap = min(cap, int(requested))
                env["STRATA_MIRROR_MIB"] = str(cap)
            engine_args.extend(["--conversation-cache-mib", str(budget.conversation_cache_mib)])
            tokenizer_path = plan["tokenizer"]
            extra_cfg = {"arch": model.arch, "drafting": "off", "log": log_file}
            if mixed_flash:
                if p_vendor != "sycl":
                    engine_args.extend(["--resident-budget-gib", str(budget.flash_next_resident_gib)])
                stride = pool.get("franken_hot_stride", 0)
                if stride and len(franken_agents) == 1 and franken_agents[0]["vendor"] != "cpu":
                    if stride not in (2, 4, 8):
                        raise ValueError("Flash-Next worker stride must be 0, 2, 4 or 8.")
                    if fam_engines.get(f"hot-stride-{p_vendor}") == primary_exe:
                        engine_args.extend(["--franken-hot-stride", str(stride)])
                    else:
                        warnings.append(f"Pool '{pool_name}': this engine does not support sharing hot experts.")
                extra_cfg["franken"] = {
                    "enabled": True, "engine": model.engine, "pack": str(pack),
                    "native": str(model_path), "cost_model": "on", "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        else:
            # Generic Flash-Next / Qwen3.6 / Ornith GGUF path.
            tok = sidecars.get("exported_tokenizer") or sidecars.get("tokenizer_dir") or str(model_path.parent)
            engine_args = [
                "--native", str(model_path),
                "--expert-cache", "auto",
                "--max-context", str(ctx),
                "--conversation-cache-mib", str(budget.conversation_cache_mib),
            ]
            if model.engine == "flash-next":
                engine_args.extend(["--resident-budget-gib", str(budget.flash_next_resident_gib)])
            tokenizer_path = tok
            extra_cfg = {"arch": model.arch, "drafting": "off", "log": log_file}
            if franken_agents:
                extra_cfg["franken"] = {
                    "enabled": True,
                    "engine": model.engine,
                    "native": str(model_path),
                    "cost_model": "on",
                    "agents": franken_agents,
                    **({"hw_profile": hw_profile_str} if hw_profile_str else {}),
                }

        model_entry: dict[str, Any] = {
            "id": entry_id,
            "name": f"{pool_name}: {model.family_title} {model.variant}",
            "gpus": gpu_ids,
            "backend": p_vendor,
            "exe": primary_exe,
            "args": engine_args,
            "cwd": str(Path(primary_exe).parent),
            "tokenizer": tokenizer_path,
            "env": env,
            "preload": preload,
            "startup_timeout_s": 1200 if model.engine == "hy4" else 600,
            **extra_cfg,
        }
        router_models.append(model_entry)

    router_cfg: dict[str, Any] = {
        "host": host,
        "port": int(port),
        "ram_limit_pct": pct,
        "ram_trim_enabled": bool(ram_trim_enabled),
        "ram_hard_cap": bool(ram_hard_cap),
        "models": router_models,
    }
    return router_cfg, warnings
