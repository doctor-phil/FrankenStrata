# FrankenStrata

Cross-vendor expert tiers for Strata: one primary engine process gains expert rows from other vendors' GPUs by dispatching to one standalone agent process per foreign vendor over POSIX shared memory (`/dev/shm`) and non-private Linux futexes.

Built and verified on a Linux rig combining an **AMD Radeon RX 7900 XTX (24 GB, `gfx1100`, HIP)** and an **Intel Arc Pro B70 (32 GB, `bmg-g31`, SYCL)** with an **AMD Ryzen 9 5900XT (16C/32T, 64 GB DDR4)**. When `--franken-agent` is omitted, Strata runs its stock single-vendor path unchanged.

## Architecture

- **One primary engine (`strata`, HIP or CUDA)** — owns the session, dense weights, KV cache, MTP drafter, routing, and Tier-0 hot experts in VRAM.
- **One agent process per additional vendor** — standalone executables (`franken-agent-sycl`, `franken-agent-hip`, `franken-agent-cuda`, and vendor-free `franken-agent-cpu` for conformance/CI) containing only that vendor's `ExpertCache` and grouped expert kernels. Because each vendor runtime lives in its own OS process, HIP, SYCL, and CUDA libraries never share an address space.
- **Row kind `3` concurrent overlap** — per-layer dispatch partitions routed experts into primary VRAM (`0`), PCIe share (`1`), in-process peer (`2`), foreign-vendor agent (`3`), and host CPU (`-1`). Agent-resident experts are excluded from `nmiss` so the PCIe share never steals them. Immediately after publishing `GpuPlanSink`, the primary rings each agent's `/dev/shm` doorbell (`FUTEX_WAKE`) so primary VRAM, foreign GPU agent(s), and host CPU overlap in parallel.
- **Wire protocol (`franken/wire/franken_wire.hpp`, `franken_ipc.{hpp,cpp}`)** — one POSIX `/dev/shm` segment per agent holding the control block, descriptor ring (`R = 8`), row arena, SPSC control/ack rings (`OPEN`, `PROMOTE`, `DEMOTE`, `RESYNC`, `BYE`), `PackIdentity` verification, and a 10 ms heartbeat counter. Experts are named only as `(layer, expert)` into the shared pack; no device pointers or vendor types ever cross the wire.
- **Phase 3 wire optimizations** — backward-compatible capability bits (`kCapQ8_1Activations`, `kCapCompactRows`) let the primary pre-quantize activations on the host with AVX2+F16C into canonical `block_q8_1` (36 B per 32 floats, 3.56x smaller than FP32) and upload straight to device `d_q8_` on native IQ layers without gate/up Hadamard rotation, while agents pack only `kind == 3` rows contiguously at the front of the row arena. Legacy v1 peers and CPU agents fall back automatically to FP32 and sparse rows.
- **`Salvaged` CPU safety floor** — every agent row is recomputable on the host CPU pool. If an agent misses a round deadline or its heartbeat goes stale for 250 ms, the primary atomically transitions the slot word to `SlotState::Salvaged`, recomputes those rows immediately on CPU, and marks the agent `Dead` after repeated salvages or death. A crashed or `SIGKILL`ed agent never hangs or corrupts generation.

## Optional Hardware Profiler (`franken-profile`)

`franken-profile` measures your rig once and writes `franken-hw-profile.json`:

- **Host CPU/RAM:** Benchmarks `strata_kernels_cpu` across a cold-DRAM working set larger than L3 cache (`>= 128 MiB`, 65+ distinct expert blobs) for batch sizes `1, 2, 4, 8`. When `--pack` is omitted, falls back to AVX-2-safe synthetic native IQ blobs (`cpu::act_quant_any()` + ggml-cpu) so non-AVX-512 CPUs run cleanly.
- **Foreign agents:** Connects to each agent over `/dev/shm`, warms kernels during `OPEN`, times 16 RAM-warm `DEMOTE`+`PROMOTE` round-trips for PCIe H2D transfer bandwidth (`pcie_h2d_gbps`, avoiding cold SSD bias), and measures batch sizes `1, 2, 4, 8, 16` to fit `T_agent(n) = a_ipc + b * n`.
- **Tier plan (`recommend_tier_plan`):** Picks the fastest primary GPU, ranks agent tiers, computes slot budgets and minimum-entry thresholds, and prints recommended CLI flags.

```sh
./build-hip-franken/franken-profile \
  --pack /work/Strata-data/packs/coder-iq1_m \
  --native /work/Strata-data/models/coder-IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --agent /franken_prof0 \
  --out franken-hw-profile.json
```

## Dynamic Multi-Tier Controller (`TierController`)

Active whenever `--franken-agent` is set:

- **Fast path (per layer, `--franken-cost-model on|off`):** Continuously fits per-agent `T_agent(n)` and `T_cpu(n)` by exponentially weighted least squares keyed on distinct experts (seeded from `--franken-profile` when supplied). Both GPU agents warm every resident `(gu_type, d_type)` layer format across 1..3 rows during `OPEN` before posting `OPEN_ACK`, and `LinearLatencyModel::observe()` rejects unseeded warmup spikes and Huber-clamps transient `>3×` outliers (`<3` consecutive) so a one-time stall cannot poison `a_ipc`. If routing a small miss count to an agent would increase `max(T_primary, T_agent, T_cpu)` relative to absorbing it on CPU, those entries stay on CPU for that layer; gated agents are probed once every 16 gated rounds to recover quickly.
- **Slow path (every `--adapt-every` rounds, `--franken-adapt-swaps N`):**
  - Deduplicates immediately with `DEMOTE` whenever the primary adopts an expert held by an agent.
  - Cascades primary-evicted experts into Tier 1..N agents when they beat the agent's coldest resident experts.
  - Promotes hot CPU misses into agent VRAM when both hysteresis and the economic move-cost break-even gate hold: `(h_in - h_out) * H_eff * (w_src - w_m) > kappa * C_move_ms`.
  - Runs `PROMOTE` reads and H2D copies asynchronously on a background refill worker and separate copy queue (Level Zero copy engine queue group 1 on Intel Battlemage; non-blocking refill stream on HIP/CUDA), publishing `PROMOTE_ACK` only after the copy completes so compute rounds never stall.

## Quick Start

### Unified launcher (`franken-strata` / `strata franken`)

Inspect discovered GPUs and the planned tiers:

```sh
python3 franken/launcher/franken_launch.py --plan
# or through the Strata terminal CLI:
python3 terminal/strata.py franken --plan
```

Run mixed-hardware generation (auto-discovers AMD + Intel GPUs, spawns and supervises agents, and guarantees process-group and `/dev/shm` cleanup on exit):

```sh
python3 franken/launcher/franken_launch.py --profile -- \
  --pack /work/Strata-data/packs/coder-iq1_m \
  --native /work/Strata-data/models/coder-IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --mtp /work/Strata-data/mtp/rt \
  --expert-profile terminal/data/expert-profile-coder-2026-11-04.bin \
  --expert-cache auto --prefill 512 \
  --spec 4 --spec-min-p 0.5 --max-context 8192 \
  --tokens-file engine/sycl/tools/data/prompt_deadlock_2744.tok --max-new 64
```

Pass `--docker-sycl` if your host does not have a native Intel Level-Zero ICD and you want the launcher to run `franken-agent-sycl` inside `strata-sycl-dev:latest`.

### Boxed Self-Contained Linux Bundle

Build and stage a standalone directory containing `hip/` (TheRock ROCm runtime libs), `sycl/` (oneAPI SYCL + Level-Zero UR runtime libs), `bin/` (`franken-agent-cpu`, `franken-profile`), `launcher/`, `franken-strata`, and `BUILD.json`:

```sh
tools/packaging/build_franken_linux.sh
# or package existing build-hip-franken/ and build-sycl-franken/:
SKIP_BUILD=1 OUT=dist/frankenstrata-linux-x86_64 tools/packaging/build_franken_linux.sh
```

Every ELF binary and bundled `.so` carries `RUNPATH $ORIGIN` and passes `tools/packaging/binary_deps.py`. End users only need standard Linux kernel GPU drivers (`amdgpu` + Intel `xe`/`i915` + `libze1`); no ROCm install and no Intel oneAPI SDK install are required.

```sh
env -i PATH=/usr/bin:/bin ./dist/frankenstrata-linux-x86_64/franken-strata --plan
```

### Serving as a Local OpenAI / Anthropic API (`strata franken serve`)

Run `strata franken serve` (alias for `franken_launch.py --serve-http` and `franken-strata serve`) to start Strata's HTTP API server (`/v1/models`, `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`) backed by mixed-vendor GPU agents. `franken_launch.py` keeps `stdout` strictly protocol-clean in pass-through `--serve` mode, auto-resolves `<pack>/tokenizer`, forwards signals cleanly, and removes temporary config files, agent containers, and `/dev/shm` segments on exit:

```sh
python3 terminal/strata.py franken serve \
  --host 127.0.0.1 --port 8080 \
  --model-name qwen3.8-flash-next-ud-iq4_xs \
  --hw-profile /path/to/Strata-data/franken-hw-profile-ud-iq4xs.json \
  --cost-model on \
  -- \
  --pack /path/to/Strata-data/packs/unsloth-ud-iq4_xs \
  --native /path/to/Strata-data/models/unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  --expert-cache auto \
  --expert-profile terminal/data/expert-profile.bin \
  --resident-budget-gib 43 \
  --mtp /path/to/Strata-data/mtp/rt \
  --spec 4 --spec-min-p 0.5 \
  --max-context 32768 --kv int8 --prefill 512
```

Options before `--`: `--host` (default `127.0.0.1`), `--port` (default `8080`), `--model-name` (default: pack folder name), `--api-key` / `--no-api-key`, `--tokenizer`, `--log-file`, and `--config-out`.

- **GitHub Copilot App (Custom OpenAI Provider):** Base URL `http://127.0.0.1:8080/v1`, Model ID `qwen3.8-flash-next-ud-iq4_xs`, API key `local` (or the `--api-key` value you passed).
- **Claude Code:** `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` and `ANTHROPIC_API_KEY=local` (or your `--api-key`).
- **OpenCode / OpenAI clients:** `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` and model `qwen3.8-flash-next-ud-iq4_xs`.

### Opt-in `serve` Integration (Manual Config JSON)

Add a `"franken"` block to a Strata run config JSON to supervise mixed-vendor agents under `terminal/serve/server.py`:

```json
{
  "franken": {
    "enabled": true,
    "hw_profile": "franken-hw-profile.json",
    "cost_model": "on",
    "adapt_swaps": 16,
    "agents": [
      { "vendor": "sycl", "device": 0, "shm": "/franken_serve0" }
    ]
  }
}
```

## Measured Results

Measured on one rig: **AMD Ryzen 9 5900XT (16C/32T, 64 GB DDR4-3200)**, **AMD RX 7900 XTX 24 GB (`gfx1100`, PCIe Gen4 x8)**, and **Intel Arc Pro B70 32 GB (`bmg-g31`, PCIe Gen3 x8)** on Ubuntu 26.04. Common protocol: greedy (`--temperature 0`), `--spec 4 --spec-min-p 0.5 --max-context 8192 --prefill 512`, `engine/sycl/tools/data/prompt_deadlock_2744.tok` (2,743 prompt tokens), 64 generated tokens, MTP drafter.

### Full-Model `Qwen3.8-Flash-Next UD-IQ4_XS` on Strata `v0.2.23` / Engine `0.1.70` (55.43 GiB, 24,576 experts, no VRAM caps)

Model: **Unsloth `UD-IQ4_XS`** (`48` layers, `512` experts/layer = `24,576` routed experts, `55.43 GiB` total expert weights, `k = 10`, `H = 2560`, `terminal/data/expert-profile.bin`, `STRATA_PREFILL_CPU_SHARE=0`). Neither card can hold the model alone (`6,472` slots on 7900 XTX; `10,777` slots on Arc Pro B70), while both together hold **81.6%–84.9%** of experts in GPU VRAM.

<p align="center">
  <img src="franken/docs/ud-iq4xs-benchmark.svg" width="900" alt="FrankenStrata full-model decode throughput on Qwen3.8-Flash-Next UD-IQ4_XS (Strata v0.2.23 / engine 0.1.70), sorted descending by decode tok/s">
</p>

| Configuration (`v0.2.23` / engine `0.1.70`) | Tier-0 + Tier-1 VRAM Slots (/ 24,576) | Decode tok/s | Prefill tok/s | CPU Exp/Layer (dist / routed) | Agent Stats (`fit`, gated, promotes, salvages) | Token parity vs solo |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **Mixed 7900 XTX + B70 (dynamic, CM on + `franken-profile`)** | `6,472 + 13,582` (**81.6%**) | **52.59 (3.42× XTX)** | **223.10** | **0.97 / 1.24** | `0.067+0.013·n ms`, `11` gated (0.8%), `16/16` async prom, `2` salv | **64/64 exact** |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `auto`) | `10,777` (43.9%) | **49.40** | 140.80 | 2.58 / 3.19 | — | **64/64 exact** |
| Reverse Mixed B70 + 7900 XTX (dynamic, CM on + `franken-profile`) | `10,777 + 10,106` (**84.9%**) | **46.43 (+10.3% vs rev static)** | 130.90 | 2.20 / 2.77 | `0.397+0.010·n ms`, `802` gated (tiny 1–2 ent), `6/6` async prom, **0** salv | 8/64 prefix* |
| Mixed 7900 XTX + B70 (static / CM off) | `6,465 + 13,582` (**81.6%**) | **46.13 (3.00× XTX)** | **226.44** | **0.95 / 1.21** | `0.069+0.013·n ms`, `0` gated, `1,298/1,299` rds, `1` salv | **64/64 exact** |
| Reverse Mixed B70 + 7900 XTX (static / CM off) | `10,777 + 10,100` (**84.9%**) | **42.10 (-14.8% vs B70)** | 143.16 | **0.64 / 0.80** | `0.214+0.027·n ms`, `0` gated, `1,053/1,056` rds, `3` salv | **64/64 exact** |
| Solo AMD RX 7900 XTX 24 GB (HIP `gfx1100`, `auto`) | `6,472` (26.3%) | **15.38** | 192.22 | 6.27 / 7.85 | — | XTX solo baseline |

*\*In Reverse dynamic mode, gating mixes HIP and CPU layers on the same token, shifting a near-tied top-2 logit at token 8 (`"optimization"` vs `"new"`, coherent English). Reverse static (all B70 misses on HIP) matches Solo XTX and Solo B70 **64/64** identically.*

Key takeaways on full-model `UD-IQ4_XS` (`v0.2.23` / `0.1.70`):

- **Fastest overall configuration:** **Mixed 7900 XTX + B70 (dynamic, CM on + `franken-profile`)** reaches **52.59 tok/s** decode (**3.42×** Solo 7900 XTX, **+14.0%** over Static Mixed, and **+6.5%** over Solo Arc Pro B70) while retaining **223.10 tok/s** prefill (**+58.5%** faster than Solo B70's `140.80 tok/s`) and **64/64 exact token parity**.
- **Eliminates host GTT pressure:** Solo 7900 XTX holds `6,472` experts in VRAM and pins a `41.29 GiB` RAM complement (> the host's `30.35 GiB` AMDGPU GTT limit), leaving `6.27` distinct CPU misses/layer plus PCIe reads (`15.38 tok/s`). Adding B70 (`13,582` slots, `30.63 GiB` VRAM) cuts CPU misses by 85% (`0.97` distinct/layer) and drops PCIe misses to `0.00/layer`.
- **Impact of `OPEN` warmup, outlier-resistant cost model, and RAM-warm H2D profiling:** Before these fixes, cold round-0 kernel loads poisoned `a_ipc` to `2.027 ms` and locked out `1,290/1,311` rounds (98.4%), while cold NTFS SSD reads during profiling inflated `C_move` to `6.08 ms` (`0.40 GB/s`) and rejected all `380` promotion candidates (`29.83 tok/s`). With per-format warmup (`12.0 ms` on B70, `97.4 ms` on XTX), outlier clamping, and RAM-warm `DEMOTE`+`PROMOTE` probing (`3.68 GB/s` / `0.658 ms` B70; `5.55 GB/s` / `0.436 ms` XTX), dynamic CM-on jumped **+76.3%** (`29.83 -> 52.59 tok/s`) with `16/16` async copy-engine promotes and only `11` tiny 1-entry rounds gated.

### `Qwen3.8-Flash-Next Coder IQ1_M` on Strata `v0.2.22` / Engine `0.1.69` (12,288 experts)

Model: **Qwen3.8-Flash-Next Coder IQ1_M** (`48` layers, `256` experts/layer = `12,288` total experts, `k = 10`, `H = 2560`, MTP drafter), built on **Strata `v0.2.22` (engine `0.1.69`)** (`build-hip-franken` + `build-sycl-franken` / boxed bare-host `franken-agent-sycl`).

<p align="center">
  <img src="franken/docs/decode-benchmark.svg" width="900" alt="FrankenStrata decode throughput on Qwen3.8-Flash-Next Coder IQ1_M (Strata v0.2.22 / engine 0.1.69), sorted descending by decode tok/s">
</p>

#### End-to-End Decode & Parity (`Coder IQ1_M`, `prompt_deadlock_2744.tok`, 64 generated tokens)

| Configuration (`v0.2.22` / engine `0.1.69`) | Decode tok/s | Prefill tok/s | Salvages | Agent `launch / wait / copy` (ms/rd) | Token parity vs solo |
| --- | ---: | ---: | ---: | --- | --- |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `12,288/12,288` resident) | **77.03** | 702.46 | — | — | **64/64 exact** |
| Mixed 7900 XTX + B70 (`auto` + `3,200` slots, cost-model on + `franken-profile`) | **76.57 (+2.6%)** | 938.96 | **0** | `0.003 / 0.283 / 0.002` | **64/64 exact*** |
| Mixed 7900 XTX + B70 (`auto` + `3,200` slots, static / cost-model off) | **76.21 (+2.2%)** | 964.57 | **0** | `0.132 / 1.834 / 0.021` | **64/64 exact*** |
| Solo AMD RX 7900 XTX 24 GB (HIP `gfx1100`, `auto` = `9,121/12,288` slots) | **74.60** | 965.05 | — | — | XTX auto baseline (64/64) |
| **Mixed 7900 XTX + B70 (cap `5,000` + `3,000`, 3-tier dynamic + cost-model on)** | **72.20 (+9.5%)** | 729.23 | **0** | `0.079 / 0.698 / 0.039` | **64/64 exact** (`27/27` async promotes, `146` demotes) |
| Mixed 7900 XTX + B70 (cap `5,000` + `3,000`, static / cost-model off) | **70.86 (+7.5%)** | 738.17 | **0** | `0.221 / 1.494 / 0.058` | **64/64 exact** (`1,130/1,130` rounds) |
| Solo AMD RX 7900 XTX 24 GB (HIP `gfx1100`, `--expert-cache 5000`) | **65.94** | 715.50 | — | — | XTX 5k baseline (64/64) |
| **Reverse Mixed B70 + 7900 XTX HIP (cap `5,000` + `3,000`, 3-tier dynamic + CM on)** | **59.09 (+7.4%)** | 273.49 | 1 | `0.005 / 2.257 / 0.002` | **64/64 exact** vs B70 5k† |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `--expert-cache 5000` → 6,519 slots) | **55.00** | 273.08 | — | — | B70 5k baseline (64/64) |
| Reverse Mixed B70 + 7900 XTX HIP (cap `5,000` + `3,000`, static / CM off) | **52.71 (-4.2%)** | 273.61 | 2 | `0.232 / 9.197 / 0.074` | **64/64 exact** vs B70 5k (`1,066/1,068` rounds)† |

*\*On `v0.2.22`, `gfx11` enables dynamic `STRATA_PREFILL_CPU_SHARE` by default, which drifted between share `0.82` and `0.84` on the two `auto` mixed runs (59/64, first diff at token 59). With `STRATA_PREFILL_CPU_SHARE=0`, both `auto` static and `auto` cost-model-on match solo **64/64** identically.*
*†Reverse direction runs SYCL AOT `strata` inside `strata-sycl-dev:latest` paired with host `franken-agent-hip` over `/dev/shm`. On round 0, cold HIP code-object loading (~60 ms) tripped 1–2 deadline salvages (warming `franken-agent-hip` on `OPEN` is a planned follow-up); the dynamic run used the same `--adapt-every 4 --adapt-swaps 32 --franken-adapt-swaps 16 --franken-cost-model on --franken-profile` flags as the forward capped dynamic run (with default `--adapt-swaps` and `--franken-deadline-ms 120`, reverse dynamic ran `54.44 tok/s`, 0 salvages, 64/64 exact).*

Key takeaways on `v0.2.22` (`0.1.69`):

- **Full VRAM (`auto`):** Because `Coder IQ1_M` fits 100% inside the 32 GB B70 (`12,288/12,288` slots), Solo B70 reaches `77.03 tok/s` decode (`702.46 tok/s` prefill). Pairing the 24 GB 7900 XTX (`9,121/12,288` slots) with the B70 agent brings decode from `74.60 -> 76.57 tok/s` (+2.6%) while keeping the 7900 XTX's `939–965 tok/s` prefill (+34% faster prefill than Solo B70).
- **Under VRAM pressure (models larger than any single GPU, simulated via 5,000-slot primary cap + 3,000-slot B70 tier):** 3-tier dynamic swapping with async copy-engine `PROMOTE` and move-cost gating beats both Solo 7900 XTX (`65.94 -> 72.20 tok/s`, **+9.5%**) and static placement (`70.86 -> 72.20 tok/s`) with **0 salvages** and **64/64 exact token parity**.

### Hardware Profiler (`franken-profile`, `v0.2.23` on `UD-IQ4_XS`)

- **Host CPU (144.4 MiB cold-DRAM working set, 65 distinct `UD-IQ4_XS` blobs):** `T_cpu(n) = 0.036 + 0.047 * n ms` (`n=1: 0.09 ms`, `n=2: 0.13 ms`, `n=4: 0.22 ms`, `n=8: 0.42 ms`).
- **Arc Pro B70 (`franken-agent-sycl` over `/dev/shm`, `q8_1=1`, `compact=1`, `13,582` slots):** `T_b70(n) = 0.026 + 0.011 * n ms`, RAM-warm H2D **`3.68 GB/s`** (`C_move = 0.658 ms`, Level Zero copy engine, USM staging coherency: **PASS**).
- **RX 7900 XTX (`franken-agent-hip` over `/dev/shm`, `q8_1=1`, `compact=1`, `10,102` slots):** `T_hip(n) = 0.088 + 0.001 * n ms`, RAM-warm H2D **`5.55 GB/s`** (`C_move = 0.436 ms`, pinned staging coherency: **PASS**).

### Phase 0–3 Conformance, Kill Drill & Accuracy Verification

- **Phase 0 SYCL Spike on B70 (1,200 real captured Coder IQ1_M windows):** 12,288/12,288 slots filled in **17.37 s**; row divergence vs CPU reference (560 sampled entries): `rel_l2` median **`1.411e-02`** (p99 `1.802e-02`), `max_abs/rms` median **`5.336e-02`**, cosine median **`0.9999`**; B70 median **`0.315 ms`** vs CPU **`11.61 ms`** (~37x faster per window).
- **Mid-generation `SIGKILL` drill (Phase 1–2):** killing `franken-agent-sycl` mid-generation triggered `3` salvages → `Dead` transition, seamless host CPU fallback, **0 hangs**, **0 NaNs**, and **64/64 exact token parity**.
- **CPU conformance & bare-host boxed bundle (`p128.tok`):** `HIP + franken-agent-cpu` matched **64/64** tokens; the `v0.2.22` boxed bundle (**784 MiB** total, `strata 0.1.69`, `env -i`, no Docker, no system ROCm or oneAPI) passed `tools/packaging/binary_deps.py` on `hip/`, `sycl/`, and `bin/` and drove all four `v0.2.22` mixed benchmarks directly on bare host with zero `/dev/shm` leaks.

## What Was Tested vs Not Tested

- **Tested:**
  - C++ Release unit tests on `v0.2.23` (`0.1.70`): `franken_ipc_test` (5/5), `franken_phase2_test` (6/6, including `test_cost_model_cold_start_spike_resilience`), `franken_phase3_test` (3/3), and `franken-profile --help` + no-`--pack` run on Zen 3 AVX-2.
  - Python launcher unit tests: `pytest terminal/tests/terminal/test_franken_launcher.py` (8/8, including `serve` alias, stdout-clean `--serve` pass-through, `--serve-http` config/command assembly, and agent-only profile primary selection) and `terminal/strata.py franken --plan`.
  - Live HTTP API smoke test via `strata franken serve` on RX 7900 XTX + Arc Pro B70 with `UD-IQ4_XS` (`32,768` context, `int8` KV): verified `GET /v1/models`, `POST /v1/chat/completions` (non-streaming `53.2 tok/s` and streaming SSE `44.3 tok/s`), and `POST /v1/responses` (`49.8 tok/s`), with B70 SYCL agent serving `4,992/4,992` rounds (`69,305` entries, `224` async promotes, `0.176 ms` avg compute) and clean `SIGTERM` teardown leaving 0 containers and 0 `/dev/shm/franken*` files.
  - Boxed Linux bundle (`tools/packaging/package_franken.py`): `tools/packaging/binary_deps.py` ELF closure on `hip/`, `sycl/`, `bin/`, `env -i` launch check (`strata 0.1.69`), and bare-host SYCL agent execution across all four `v0.2.22` mixed runs.
  - Real hardware runs on RX 7900 XTX (HIP) + Arc Pro B70 (SYCL) + Ryzen 9 5900XT (CPU) with both **`Qwen3.8-Flash-Next UD-IQ4_XS` (`v0.2.23`, 55.43 GiB, 24,576 experts, no VRAM caps)** (Solo XTX, Solo B70, Mixed XTX+B70 static & dynamic CM-on, Reverse B70+XTX static & dynamic CM-on, `franken-profile`) and **`Qwen3.8-Flash-Next Coder IQ1_M` (`v0.2.22`, 12,288 experts)** (auto + cap 5,000, forward & reverse, Phase 0 SYCL spike, CPU conformance, and mid-generation `SIGKILL` drill).
- **Not tested:**
  - `franken-agent-cuda` on NVIDIA hardware (compiles under `STRATA_ENABLE_CUDA`; this rig has no NVIDIA GPU).
  - Canonical `s2` packs and `Qwen3.6-35B-A3B` end-to-end mixed-GPU runs.
  - Windows and macOS (the POSIX `/dev/shm` + Linux futex IPC layer is Linux-only).

## Files & Design

- `franken/` — wire protocol, IPC, CPU/SYCL/HIP/CUDA agents, `AgentTier`, hardware profiler, `TierController`, launcher, decode chart SVG, and unit tests (see [franken/README.md](franken/README.md)).
- `tools/packaging/build_franken_linux.sh` and `tools/packaging/package_franken.py` — self-contained Linux bundle builder and ELF dependency verifier.
- Full design notes: `~/workspace/research_notes/strata-multi-gpu-recon/DESIGN.md` and `REPORT.md`.
