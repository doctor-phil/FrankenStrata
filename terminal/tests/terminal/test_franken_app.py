"""Tests for FrankenStrata Studio, all-Strata catalog fit rules, N-GPU pool planner, and RamGovernor."""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from franken.app.catalog import (
    CATALOG,
    CATALOG_BY_KEY,
    discover_local_engines,
    discover_local_models,
    evaluate_model_fit,
)
from franken.app.pool_planner import compile_pools_to_router_config
from franken.app.studio import StudioController, StudioServer
from franken.launcher.ram_governor import (
    DEFAULT_RAM_LIMIT_PCT,
    clamp_ram_limit_pct,
    compute_pool_budgets,
    linux_cgroup_prefix,
    should_trim_process,
    system_memory_info,
)

GIB = 1024 ** 3


def test_ram_budget_math_splits_across_simultaneous_pools():
    b1 = compute_pool_budgets(64 * GIB, ram_limit_pct=75, num_simultaneous_pools=1)
    b2 = compute_pool_budgets(64 * GIB, ram_limit_pct=75, num_simultaneous_pools=2)
    b3 = compute_pool_budgets(64 * GIB, ram_limit_pct=75, num_simultaneous_pools=3)

    assert b1.ram_limit_pct == 75
    assert b1.total_limit_gib == 48.0
    assert b1.os_keep_gib == 16
    assert b2.per_pool_ram_gib < b1.per_pool_ram_gib
    assert b3.per_pool_ram_gib < b2.per_pool_ram_gib
    # Conversation cache stays bounded so simultaneous pools never grab 14.5 GiB each.
    assert 512 <= b2.conversation_cache_mib <= 4096
    assert b1.hard_ws_per_proc_bytes >= 4 * GIB
    # Clamping enforces safe slider range.
    assert clamp_ram_limit_pct(5) == 25
    assert clamp_ram_limit_pct(100) == 95
    assert clamp_ram_limit_pct(None) == DEFAULT_RAM_LIMIT_PCT

    # Trim safety guard: trims Qwen4 clean mmap bloat (WS >> Private),
    # never pages out Hy4 private VirtualAlloc arena or GPU workers (WS <= Private).
    assert should_trim_process(30 * GIB, 9 * GIB) is True
    assert should_trim_process(21 * GIB, 38 * GIB) is False
    assert should_trim_process(0, 26 * GIB) is False


def test_ram_budget_unified_memory_mac():
    mac = compute_pool_budgets(64 * GIB, ram_limit_pct=75, num_simultaneous_pools=1, unified_memory=True)
    disc = compute_pool_budgets(64 * GIB, ram_limit_pct=75, num_simultaneous_pools=1, unified_memory=False)
    assert mac.per_pool_ram_gib <= disc.per_pool_ram_gib
    info = system_memory_info()
    assert info["total_bytes"] > 0
    assert 0.0 <= info["used_pct"] <= 100.0


def test_linux_cgroup_prefix_non_linux_is_empty():
    assert linux_cgroup_prefix(16 * GIB, platform_override="windows") == []
    assert linux_cgroup_prefix(16 * GIB, platform_override="macos") == []


def test_catalog_covers_all_strata_families_and_fit_rules():
    families = {m.family_id for m in CATALOG}
    assert {"qwen4", "inkling", "hy4", "flash-next", "ling32", "qwen36", "ornith"}.issubset(families)

    xtx = {"id": "hip:0", "vendor": "hip", "index": 0, "name": "RX 7900 XTX", "vram_gib": 24.0}
    b70 = {"id": "sycl:0", "vendor": "sycl", "index": 0, "name": "Arc Pro B70", "vram_gib": 32.0}
    rtx = {"id": "cuda:0", "vendor": "cuda", "index": 0, "name": "RTX 4090", "vram_gib": 24.0}

    # Inkling SQ-20 fits 100% in 7900 XTX VRAM.
    fit_ink = evaluate_model_fit(CATALOG_BY_KEY["inkling/SQ-20"], [xtx], ram_budget_gib=20.0)
    assert fit_ink.fits and fit_ink.tier == "All-VRAM"

    # Intel can run a standalone Hy4 engine. Only a Franken primary can coordinate workers.
    for tier in ("SQ-64", "SQ-96", "SQ-128"):
        hy4 = CATALOG_BY_KEY[f"hy4/{tier}"]
        fit = evaluate_model_fit(hy4, [b70], ram_budget_gib=32.0)
        assert fit.fits and fit.primary_gpu_id == "sycl:0" and not fit.worker_gpu_ids
        assert not evaluate_model_fit(hy4, [b70], include_cpu=True).fits
        assert not evaluate_model_fit(hy4, [b70, dict(b70, id="sycl:1")]).fits
    assert not evaluate_model_fit(CATALOG_BY_KEY["hy4/GGUF-Q4_K_M"], [b70]).fits

    fit_hy4_pool = evaluate_model_fit(
        CATALOG_BY_KEY["hy4/SQ-64"], [xtx, b70], include_cpu=True, ram_budget_gib=32.0, preferred_primary="sycl:0",
    )
    assert fit_hy4_pool.fits
    assert fit_hy4_pool.primary_gpu_id == "hip:0"
    assert fit_hy4_pool.worker_gpu_ids == ["sycl:0"]
    assert fit_hy4_pool.vram_coverage_pct >= 80

    # NVFP4 requires NVIDIA CUDA primary; rejected on AMD+Intel pool, accepted when RTX is in the pool.
    fit_nv_bad = evaluate_model_fit(CATALOG_BY_KEY["nvfp4/NVFP4"], [xtx, b70], ram_budget_gib=32.0)
    assert not fit_nv_bad.fits
    fit_nv_ok = evaluate_model_fit(CATALOG_BY_KEY["nvfp4/NVFP4"], [rtx, b70], ram_budget_gib=32.0)
    assert fit_nv_ok.fits and fit_nv_ok.primary_gpu_id == "cuda:0"


@pytest.mark.parametrize("vendor,vram", [("hip", 24), ("cuda", 16)])
def test_mixed_flash_next_requires_worker_primary_and_pack(tmp_path: Path, monkeypatch, vendor, vram):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("franken.app.studio.discover_gpus", lambda: [])
    # Match the simulated 64 GiB machine passed to the launch planner below.
    monkeypatch.setattr("franken.app.studio.system_memory_info",
                        lambda: {"total_bytes": 64 * GIB, "used_bytes": 16 * GIB, "unified_memory": False})
    ext = ".exe" if sys.platform.startswith("win") else ""
    binaries = tmp_path / "engines" / vendor
    binaries.mkdir(parents=True)
    stock = binaries / ("strata" + ext)
    stock.write_bytes(b"--expert-profile")
    model = tmp_path / "models" / "unsloth-UD-IQ4_XS"
    model.mkdir(parents=True)
    shard = model / "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00001.gguf"
    shard.touch()
    ctrl = StudioController(config_dir=tmp_path / "studio", repo_root=tmp_path)
    ctrl.gpus = [{"id": vendor + ":0", "vendor": vendor, "index": 0, "vram_gib": vram},
                 {"id": "sycl:0", "vendor": "sycl", "index": 0, "vram_gib": 32}]
    key = "unsloth/UD-IQ4_XS"
    pool = {"id": "pair", "gpus": [vendor + ":0", "sycl:0"], "primary_gpu": vendor + ":0",
            "model_key": key, "context": 32768}

    def refresh():
        ctrl.local_engines = discover_local_engines([binaries], repo_root=tmp_path)
        ctrl.local_models = discover_local_models([tmp_path / "models"])
        return ctrl.evaluate_pools([pool])["pools"]["pair"]["models"][key]

    def plan(settings):
        cfg, _ = compile_pools_to_router_config(
            [settings], gpus=ctrl.gpus, local_engines=ctrl.local_engines, local_models=ctrl.local_models,
            cache_root=tmp_path, total_ram_bytes=64 * GIB, unified_memory=False, prepare_artifacts=False,
        )
        return cfg["models"][0]

    assert refresh()["blocked"] == "Needs SYCL worker"
    with pytest.raises(ValueError, match="franken-agent-sycl"):
        plan(pool)
    worker = binaries / "flash-next-sycl" / ("franken-agent-sycl" + ext)
    worker.parent.mkdir()
    worker.touch()
    assert "worker support" in refresh()["blocked"]
    assert "agent-sycl" not in ctrl.local_engines.get("q4-lite", {})
    with pytest.raises(ValueError, match="--franken-agent"):
        plan(pool)
    primary = binaries / ("strata-franken" + ext)
    primary.write_bytes(b"--franken-agent\0--franken-cost-model")
    assert refresh()["blocked"] == "Needs prepared pack"
    with pytest.raises(ValueError, match="prepare the Strata pack"):
        plan(pool)
    pack = tmp_path / "packs" / "unsloth-ud-iq4_xs"
    (pack / "tokenizer").mkdir(parents=True)
    for name in ("dense.bin", "index.txt", "native_experts.txt", "tokenizer/vocab.json"):
        (pack / name).touch()
    assert refresh()["ready_to_launch"]
    entry = plan(pool)
    args, mixed = entry["args"], entry["franken"]
    assert entry["exe"] == str(primary)
    assert args[args.index("--pack") + 1] == mixed["pack"] == str(pack)
    assert args[args.index("--native") + 1] == mixed["native"] == str(shard)
    assert Path(args[args.index("--expert-profile") + 1]).name == "expert-profile.bin"
    assert mixed["agents"][0]["binary"] == str(worker)
    from franken.launcher.franken_launch import AgentLaunchSpec, build_agent_command
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    spec = AgentLaunchSpec(vendor="sycl", device_index=1, shm_name="test", binary=worker)
    cmd, env, _ = build_agent_command(spec, pack_dir=str(pack), native_gguf=str(shard), platform_override="win32")
    assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"
    assert "--device" not in cmd and cmd[cmd.index("--pack") + 1] == str(pack)
    assert "--resident-budget-gib" in args
    assert entry["tokenizer"] == str(pack / "tokenizer")
    split = dict(pool, franken_hot_stride=4, optimize_cost_model=True)
    assert not refresh()["can_share_hot_experts"]
    assert "--franken-hot-stride" not in plan(split)["args"]
    primary.write_bytes(b"--franken-agent\0--franken-cost-model\0--franken-hot-stride")
    assert refresh()["can_share_hot_experts"]
    assert "--franken-hot-stride" not in plan(pool)["args"]
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir(exist_ok=True)
    (profile_dir / "pair-hw-profile.json").touch()
    entry = plan(split)
    assert "hw_profile" not in entry["franken"]
    assert entry["args"][entry["args"].index("--franken-hot-stride") + 1] == "4"
    profile = profile_dir / "pair-unsloth-UD-IQ4_XS-hw-profile.json"
    profile.touch()
    assert plan(split)["franken"]["hw_profile"] == str(profile)
    with pytest.raises(ValueError, match="stride"):
        plan(dict(pool, franken_hot_stride=3))
    solo = plan(dict(pool, gpus=[vendor + ":0"]))
    assert solo["exe"] == str(stock) and "franken" not in solo
    assert plan(dict(split, gpus=[vendor + ":0"])) == solo


def test_separate_intel_pool_uses_primary_and_prepared_pack(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("franken.app.studio.discover_gpus", lambda: [])
    mem = {"total_bytes": 64 * GIB, "used_bytes": 16 * GIB, "unified_memory": False}
    monkeypatch.setattr("franken.app.studio.system_memory_info", lambda: mem)
    monkeypatch.setattr("franken.app.pool_planner.system_memory_info", lambda: mem)
    monkeypatch.delenv("STRATA_MIRROR_MIB", raising=False)
    monkeypatch.delenv("STRATA_INTEL_RESIDENT_ARENA", raising=False)
    monkeypatch.setattr("strata_cli.launch.adopt.intel_driver", lambda: "xe")
    ext = ".exe" if sys.platform.startswith("win") else ""
    engines = tmp_path / "engines"
    for directory, binary in (("engine-sycl", "strata"), ("qwen4-sycl", "strata"),
                              ("hy4", "franken-agent-hy4-sycl")):
        folder = engines / directory
        folder.mkdir(parents=True)
        (folder / (binary + ext)).touch()
    gpu = {"id": "sycl:0", "vendor": "sycl", "index": 0, "vram_gib": 32.0}
    pool = {"id": "solo", "gpus": ["sycl:0"], "model_key": "hy4/SQ-64", "context": 8192}
    weights = tmp_path / "models" / "hy4"
    weights.mkdir(parents=True)
    (weights / "Hy4-Flash-SQ-64.strata").touch()
    (weights / "Hy4-Flash-Engram-Q8.strata").touch()
    model_dir = tmp_path / "models" / "unsloth-UD-IQ4_XS"
    model_dir.mkdir()
    (model_dir / "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00001.gguf").touch()
    ctrl = StudioController(config_dir=tmp_path / "studio", repo_root=tmp_path)
    ctrl.gpus = [gpu]
    ctrl.local_engines = discover_local_engines([engines], repo_root=tmp_path)
    ctrl.local_models = discover_local_models([tmp_path / "models"])
    before = ctrl.evaluate_pools([pool])["pools"]["solo"]["models"]
    assert not before["hy4/SQ-64"]["ready_to_launch"]
    assert before["hy4/SQ-64"]["blocked"] == "Needs SYCL hy4 engine"
    assert before["unsloth/UD-IQ4_XS"]["blocked"] == "Needs prepared pack"

    runner = engines / "hy4" / ("strata-hy4-sycl" + ext)
    runner.touch()
    pack = tmp_path / "packs" / "unsloth-ud-iq4_xs"
    (pack / "tokenizer").mkdir(parents=True)
    for name in ("dense.bin", "index.txt", "native_experts.txt", "tokenizer/vocab.json"):
        (pack / name).touch()
    ctrl.local_engines = discover_local_engines([engines], repo_root=tmp_path)
    ctrl.local_models = discover_local_models([tmp_path / "models"])
    assert Path(ctrl.local_engines["q4-lite"]["sycl"]).parent.name == "qwen4-sycl"
    after = ctrl.evaluate_pools([pool])["pools"]["solo"]["models"]
    for key in ("hy4/SQ-64", "unsloth/UD-IQ4_XS"):
        assert after[key]["ready_to_launch"]
        cfg, _ = compile_pools_to_router_config(
            [dict(pool, model_key=key)], gpus=[gpu], local_models=ctrl.local_models,
            local_engines=ctrl.local_engines, cache_root=tmp_path, prepare_artifacts=False,
            total_ram_bytes=64 * GIB, unified_memory=False,
        )
        entry = cfg["models"][0]
        assert entry["backend"] == "sycl" and "franken" not in entry
        args = entry["args"]
        if key == "hy4/SQ-64":
            assert entry["exe"] == str(runner) and "--engram" in args
        else:
            assert Path(entry["exe"]).parent.name == "engine-sycl"
            assert args[args.index("--pack") + 1] == str(pack)
            assert "--expert-profile" in args and "--resident-budget-gib" not in args
            assert entry["tokenizer"] == str(pack / "tokenizer")
            assert "--stream-experts" in args
            limit = compute_pool_budgets(64 * GIB, 75, os_baseline_bytes=16 * GIB)
            assert entry["env"]["STRATA_MIRROR_MIB"] == str(limit.flash_next_resident_gib * 1024)


def test_three_gpu_custom_two_pool_compilation(tmp_path: Path):
    """Simulates a 3-GPU machine: Pool 1 = GPU 0 + GPU 1 (Hy4 pooled), Pool 2 = GPU 2 (Inkling)."""
    models_dir = tmp_path / "models"
    (models_dir / "hy4").mkdir(parents=True)
    (models_dir / "hy4" / "Hy4-Flash-SQ-64.strata").write_bytes(b"STRATA")
    (models_dir / "hy4" / "Hy4-Flash-Engram-Q8.strata").write_bytes(b"ENGRAM")
    (models_dir / "inkling").mkdir(parents=True)
    (models_dir / "inkling" / "Inkling-2-Mini-SQv2-20.strata").write_bytes(b"STRATA")
    (models_dir / "inkling" / "vocab.json").write_text("{}", encoding="utf-8")

    ext = ".exe" if sys.platform.startswith("win") else ""
    eng_dir = tmp_path / "engines"
    (eng_dir / "hy4-franken").mkdir(parents=True)
    (eng_dir / "hy4-franken" / "BUILD.json").write_text('{"backend": "hip"}\n', encoding="utf-8")
    for b in (f"strata-hy4{ext}", f"franken-agent-hy4-sycl{ext}", f"franken-agent-hy4-cpu{ext}"):
        (eng_dir / "hy4-franken" / b).write_bytes(b"--franken-agent --franken-cost-model")
    (eng_dir / "inkling-cuda").mkdir(parents=True)
    (eng_dir / "inkling-cuda" / f"strata-inkling{ext}").write_bytes(b"bin")

    local_models = discover_local_models([models_dir])
    local_engines = discover_local_engines([eng_dir], repo_root=tmp_path)
    assert "hy4/SQ-64" in local_models
    assert "inkling/SQ-20" in local_models

    gpus = [
        {"id": "hip:0", "vendor": "hip", "index": 0, "name": "RX 7900 XTX", "vram_gib": 24.0},
        {"id": "sycl:0", "vendor": "sycl", "index": 0, "name": "Arc Pro B70", "vram_gib": 32.0},
        {"id": "cuda:0", "vendor": "cuda", "index": 0, "name": "RTX 4090", "vram_gib": 24.0},
    ]
    pools = [
        {
            "id": "pool-1", "name": "Big Pool (AMD+Intel+CPU)",
            "gpus": ["hip:0", "sycl:0"], "primary_gpu": "hip:0",
            "include_cpu": True, "cpu_slots": 128,
            "model_key": "hy4/SQ-64", "context": 131072,
        },
        {
            "id": "pool-2", "name": "Fast Side Pool (NVIDIA)",
            "gpus": ["cuda:0"], "primary_gpu": "cuda:0",
            "include_cpu": False,
            "model_key": "inkling/SQ-20", "context": 32768,
        },
    ]

    # Tight 16 GiB host at 75% split across 2 simultaneous pools must reject Hy4 spill cleanly.
    with pytest.raises(ValueError, match="host RAM"):
        compile_pools_to_router_config(
            pools, gpus=gpus, local_models=local_models, local_engines=local_engines,
            ram_limit_pct=75, cache_root=tmp_path / "cache", log_dir=tmp_path / "logs",
            prepare_artifacts=False, total_ram_bytes=16 * GIB, unified_memory=False,
        )

    # 64 GiB discrete 3-GPU workstation compiles both simultaneous pools cleanly.
    cfg, warnings = compile_pools_to_router_config(
        pools, gpus=gpus, local_models=local_models, local_engines=local_engines,
        ram_limit_pct=75, cache_root=tmp_path / "cache", log_dir=tmp_path / "logs",
        prepare_artifacts=False, total_ram_bytes=64 * GIB, unified_memory=False,
    )
    assert not warnings
    assert cfg["ram_limit_pct"] == 75
    assert cfg["ram_trim_enabled"] is True
    assert cfg["ram_hard_cap"] is True
    assert len(cfg["models"]) == 2
    m0, m1 = cfg["models"]
    assert m0["gpus"] == ["hip:0", "sycl:0"]
    assert m0["preload"] is True
    assert m0["franken"]["engine"] == "hy4"
    assert [a["vendor"] for a in m0["franken"]["agents"]] == ["sycl", "cpu"]
    assert m1["gpus"] == ["cuda:0"]
    assert m1["preload"] is True


def test_studio_http_api_state_and_evaluate(tmp_path: Path):
    ctrl = StudioController(config_dir=tmp_path / "studio", repo_root=REPO_ROOT)
    srv = StudioServer(("127.0.0.1", 0), ctrl)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "FrankenStrata Studio" in html
            assert "RAM safety budget" in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
            st = json.load(r)
            assert st["ok"] is True
            assert len(st["catalog"]) >= 30
            assert st["settings"]["ram_limit_pct"] == 75
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/settings",
            data=json.dumps({"ram_limit_pct": 70}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.load(r)
            assert res["ok"] is True
            assert res["settings"]["ram_limit_pct"] == 70
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.stop()
        t.join(timeout=2)


def test_per_pool_cost_model_profiler_toggle_and_hw_profile_wiring(tmp_path: Path):
    models_dir = tmp_path / "models"
    (models_dir / "hy4").mkdir(parents=True)
    (models_dir / "hy4" / "Hy4-Flash-SQ-64.strata").write_bytes(b"STRATA")
    (models_dir / "hy4" / "Hy4-Flash-Engram-Q8.strata").write_bytes(b"ENGRAM")

    ext = ".exe" if sys.platform.startswith("win") else ""
    eng_dir = tmp_path / "engines" / "hy4-franken"
    eng_dir.mkdir(parents=True)
    (eng_dir / "BUILD.json").write_text('{"backend": "hip"}\n', encoding="utf-8")
    for b in (f"strata-hy4{ext}", f"franken-agent-hy4-sycl{ext}", f"franken-agent-hy4-cpu{ext}", f"franken-profile{ext}"):
        (eng_dir / b).write_bytes(b"--franken-agent --franken-cost-model")

    local_models = discover_local_models([models_dir])
    local_engines = discover_local_engines([tmp_path / "engines"], repo_root=tmp_path)
    assert "profiler" in local_engines and local_engines["profiler"]["bin"].endswith(f"franken-profile{ext}")

    gpus = [
        {"id": "hip:0", "vendor": "hip", "index": 0, "name": "RX 7900 XTX", "vram_gib": 24.0},
        {"id": "sycl:0", "vendor": "sycl", "index": 0, "name": "Arc Pro B70", "vram_gib": 32.0},
    ]
    base_pool = {
        "id": "pool-1", "name": "Combined Hy4",
        "gpus": ["hip:0", "sycl:0"], "primary_gpu": "hip:0",
        "include_cpu": True, "cpu_slots": 128,
        "model_key": "hy4/SQ-64", "context": 131072,
    }

    # Toggle OFF: no hw_profile wired, no warning.
    cfg_off, warn_off = compile_pools_to_router_config(
        [{**base_pool, "optimize_cost_model": False}],
        gpus=gpus, local_models=local_models, local_engines=local_engines,
        cache_root=tmp_path / "cache", log_dir=tmp_path / "logs",
        prepare_artifacts=False, total_ram_bytes=64 * GIB, unified_memory=False,
    )
    assert "hw_profile" not in cfg_off["models"][0]["franken"]
    assert not warn_off

    # Toggle ON before first run: still wires hw_profile path so EngineAdapter persists
    # online-learned cost-model curves on shutdown and reloads them next launch!
    prof_file = tmp_path / "cache" / "profiles" / "pool-1-hy4-SQ-64-hw-profile.json"
    cfg_first, warn_first = compile_pools_to_router_config(
        [{**base_pool, "optimize_cost_model": True}],
        gpus=gpus, local_models=local_models, local_engines=local_engines,
        cache_root=tmp_path / "cache", log_dir=tmp_path / "logs",
        prepare_artifacts=False, total_ram_bytes=64 * GIB, unified_memory=False,
    )
    assert cfg_first["models"][0]["franken"]["hw_profile"] == str(prof_file)
    assert not warn_first
    assert prof_file.parent.is_dir()

    # Verify per-family native context limits exposed in catalog metadata.
    assert 1048576 in CATALOG_BY_KEY["qwen4/Ultra"].to_dict()["contexts"]
    assert max(CATALOG_BY_KEY["hy4/SQ-64"].to_dict()["contexts"]) == 131072
    assert 524288 in CATALOG_BY_KEY["qwen/Q2_0"].to_dict()["contexts"]
    assert 262144 in CATALOG_BY_KEY["inkling/SQ-20"].to_dict()["contexts"]
    assert 262144 in CATALOG_BY_KEY["ling32/SQ-96"].to_dict()["contexts"]


def test_install_scripts_present_and_well_formed():
    inst = REPO_ROOT / "franken" / "install"
    for name in ("install_windows.ps1", "install_windows.cmd", "install_linux.sh", "install_macos.sh", "README.md"):
        p = inst / name
        assert p.is_file(), f"missing installer file: {p}"
        txt = p.read_text(encoding="utf-8")
        # Ensure zero machine-specific user paths leaked into repo installers.
        assert "C:\\Users\\Phil" not in txt
        assert "D:\\Strata-data" not in txt

@pytest.mark.parametrize("engine", ["q4-lite", "hy4", "q36", "inkling", "ling32"])
def test_worker_capabilities_and_model_profiles(tmp_path, engine, monkeypatch):
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    from franken.app.pool_planner import pool_profile_path
    from franken.launcher.franken_launch import AgentLaunchSpec, build_agent_command

    ext = ".exe" if sys.platform.startswith("win") else ""
    directory = tmp_path / (engine + "-hip")
    directory.mkdir()
    exe = directory / ("strata-" + engine + ext)
    worker = directory / ("franken-agent-" + ("" if engine == "q4-lite" else engine + "-") + "sycl" + ext)
    worker.touch()
    exe.write_bytes(b"solo")
    roles = discover_local_engines([directory], repo_root=tmp_path)[engine]
    assert roles["hip"] == str(exe) and "mixed-hip" not in roles
    exe.write_bytes(b"--franken-agent --franken-cost-model --franken-hot-stride")
    roles = discover_local_engines([directory], repo_root=tmp_path)[engine]
    assert roles["mixed-hip"] == roles["hot-stride-hip"] == str(exe)
    assert roles["agent-sycl"] == str(worker)
    model = next(m for m in CATALOG_BY_KEY.values() if m.engine == engine)
    assert pool_profile_path(tmp_path, "p", model.key) != pool_profile_path(tmp_path, "p")
    spec = AgentLaunchSpec(vendor="sycl", device_index=1, shm_name="unit", binary=worker)
    cmd, env, _ = build_agent_command(spec, "model-or-pack", "native", engine=engine, platform_override="win32")
    assert ("--pack" in cmd) == (engine == "q4-lite")
    assert ("--model" in cmd) == (engine != "q4-lite")
    if engine == "hy4":
        assert cmd[cmd.index("--device") + 1] == "1"
    else:
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"

    weights = tmp_path / "model.strata"
    devices = [dict(id=f"{v}:0", name=v, vendor=v, index=0, vram_gib=64) for v in ("hip", "sycl")]
    pool = dict(id="p", gpus=["hip:0", "sycl:0"], primary_gpu="hip:0", model_key=model.key,
                include_cpu=False, context=32768)
    artifacts = dict(path=str(weights), downloaded=True,
                     sidecars=dict(engram="engram", ple="ple", tokenizer_dir="tokenizer"))
    cfg, _ = compile_pools_to_router_config(
        [pool], gpus=devices, local_models={model.key: artifacts}, local_engines={engine: roles},
        cache_root=tmp_path, log_dir=tmp_path, prepare_artifacts=False,
        total_ram_bytes=256 * GIB, unified_memory=False)
    entry = cfg["models"][0]
    assert entry["exe"] == str(exe) and entry["franken"]["engine"] == engine
    assert entry["franken"]["agents"][0]["binary"] == str(worker)
    if engine == "q4-lite":
        assert entry["franken"]["pack"] == entry["args"][entry["args"].index("--pack") + 1]
    else:
        assert entry["franken"]["native"] == str(weights)
        assert "--expert-cache" not in entry["args"]


@pytest.mark.parametrize("name,family", [
    ("Inkling-2.strata", "inkling"), ("Inkling-2.gguf", "inkling"),
    ("Ling-3.2.strata", "ling32"), ("Qwen3.6.strata", "q36"), ("Hy4.strata", "hy4"),
])
def test_auto_worker_family(name, family):
    from franken.launcher.franken_launch import detect_engine_family
    assert detect_engine_family("auto", ["--native", name]) == family
