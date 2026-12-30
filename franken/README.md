# franken/ — FrankenStrata additions

FrankenStrata adds cross-OS (Linux, Windows, macOS) mixed-vendor multi-GPU expert
offloading and concurrent multi-model serving (`strata franken serve-multi`) across
all Strata engines. New code lives in `franken/`; upstream touch-points are strictly
opt-in behind `--franken-agent` (when omitted, stock single-vendor Strata behavior is
unchanged).

## File map

| File | What it is |
|---|---|
| `wire/franken_wire.hpp` | Pure C++17 wire layout spec: control block, descriptor/row rings, control/ack SPSC rings, slot state machine (`Empty -> Published -> Claimed -> Done \| Salvaged`), `PackFormat::SingleFile = 2`, constants. |
| `wire/franken_ipc.{hpp,cpp}` | Cross-OS shared memory + cross-process wake + portable `FileReader::pread_exact`: Linux POSIX `/dev/shm` + non-private `SYS_futex`; Windows `CreateFileMappingA`/`MapViewOfFile` + named Win32 `Event` + `OVERLAPPED` `ReadFile`; macOS `shm_open` (`<= 30`-char `PSHMNAMLEN`) + named semaphores. |
| `wire/pack_identity.hpp` | Deterministic FNV-1a `PackIdentity` for directory packs (`Native`, `Canonical`) and monolithic `.strata`/`.gguf` files (`SingleFile`). |
| `primary/agent_tier.{hpp,cpp}` | Primary-side `AgentTier` managing 1..N foreign-vendor agents (`--franken-agent`, `--franken-deadline-ms`), `q8_1` + compact row negotiation, disjoint `OPEN`, kind-3 overlap, `PROMOTE`/`DEMOTE`/`RESYNC`, deadline salvage -> CPU fallback, 250 ms heartbeat staleness -> `Dead`. |
| `primary/engine_adapter.hpp` | Reusable header-only adapter encapsulating `AgentTier` + `TierController` (`open_agents`, `dispatch_layer`, `finish_and_salvage`, `on_adapt_round`, `on_kv_evict`) used by `strata-ling32`, `strata-inkling`, `strata-q36`, and `strata-hy4`. |
| `control/tier_controller.{hpp,cpp}` | Dynamic multi-tier controller: online latency cost model (`--franken-cost-model on\|off`), deduplication `DEMOTE`, primary-evicted & Elastic KV (`on_kv_evict`) cascade into Agent VRAM, and move-cost-gated async `PROMOTE`. |
| `profiler/hw_profile.{hpp,cpp}`, `profiler/franken_profile.cpp` | Hardware profile JSON (`franken-hw-profile.json`), cold-DRAM CPU & RAM-warm agent H2D profiler CLI (`franken-profile`), and `recommend_tier_plan`. |
| `agent/agent_loop.{hpp,cpp}` | Vendor-neutral agent runtime: attaches shm, verifies `PackIdentity` + `Geometry`, 10 ms heartbeat thread, `OPEN`/`PROMOTE`/`DEMOTE`/`RESYNC`/`BYE`, bounded spin/park doorbell. |
| `agent/franken_agent_cpu.cpp` | Vendor-free CPU conformance/CI agent for `flash_next` & `q4_lite` (incl. `STRATA_HAVE_Q4S`). |
| `agent/franken_agent_sycl.cpp` | Intel Arc SYCL agent (`flash_next` & `q4_lite` + `STRATA_HAVE_Q4S`): USM staging, `q8_1` activations, compact rows, async Level Zero copy-engine `PROMOTE`. |
| `agent/franken_agent_gpu.cpp` | AMD HIP (`franken-agent-hip`) / NVIDIA CUDA (`franken-agent-cuda`) agent for `flash_next` & `q4_lite` + `STRATA_HAVE_Q4S`. |
| `agent/franken_agent_ling32.cpp` | `Ling-3.2-Air` `.strata` agent (`franken-agent-ling32-{hip,cuda,sycl,cpu}`). |
| `agent/franken_agent_inkling.cpp` | `Inkling-2-Mini` `.strata` v1.1 agent (`franken-agent-inkling-{hip,sycl,cpu}`). |
| `agent/franken_agent_q36.cpp` | `Qwen3.6-35B-A3B` / `Ornith-1.5` GGUF agent (`franken-agent-q36-{hip,cuda,sycl,cpu}`). |
| `agent/franken_agent_hy4.cpp`, `agent/hy4_device*` | `Hy4-Flash` `.strata` workers (`franken-agent-hy4-{cpu,sycl,hip,cuda}`): quantized host/device residency, compact unweighted rows, warmup, bounded OPEN and PROMOTE/DEMOTE. GPU workers run Hy4 kernels, never `CpuExperts` under a GPU label. |
| `launcher/franken_launch.py` | Cross-OS unified launcher (`strata franken ...` / `franken-strata`): Linux/Windows/macOS GPU discovery (incl. 64-bit Windows VRAM), `--engine auto\|flash-next\|q4-lite\|ling32\|inkling\|q36\|hy4`, profiling, `serve`, `serve-multi`, and `app` dispatch. |
| `launcher/franken_router.py`, `launcher/ram_governor.py` | Router and RAM safety budget (`--ram-limit-pct`): stops managed pools at the configured system-RAM threshold and blocks automatic reload. Per-process working-set controls and engine budgets are not a global memory cap. Also provides concurrent SSE routing, auto-swapping, and `/proxy/{id}/`. |
| `app/studio.py`, `app/catalog.py`, `app/pool_planner.py`, `app/studio_ui.html` | Cross-OS **FrankenStrata Studio** (`strata franken app`): flexible N-GPU/CPU multi-pool builder, full Strata model catalog (downloaded & non-downloaded) with per-pool hardware fit checks, live RAM limit slider, and inline Strata download/launch. |
| `install/` | Zero-admin desktop & CLI installers for **Windows** (`install_windows.ps1` / `.cmd`), **Linux / Ubuntu** (`install_linux.sh`), and **macOS** (`install_macos.sh`, `.app` bundle). See [install/README.md](install/README.md). |
| `tests/franken_ipc_test.cpp`, `franken_phase2_test.cpp`, `franken_phase3_test.cpp` | GPU-less cross-OS C++ unit tests (IPC/SingleFile, Profiler/Controller/Elastic KV cascade, Phase 3 `q8_1`/async `PROMOTE`/move-cost gate) run on Ubuntu and Windows in `.github/workflows/franken-ci.yml`. |
| `../terminal/tests/terminal/test_franken_launcher.py`, `test_franken_router.py` | Cross-OS `pytest` unit tests covering Linux/Windows/macOS discovery, `.exe` command assembly, teardown, concurrent multi-model routing, SSE pass-through, GPU-conflict swaps, control API, and dashboard HTML. |
| `../tools/packaging/package_franken.py`, `../tools/packaging/build_franken_linux.sh` | Self-contained boxed Linux bundle builder (`RUNPATH $ORIGIN`, `binary_deps.py` verified). |

See **[FRANKENSTRATA.md](../FRANKENSTRATA.md)** for complete Linux / Windows / macOS setup, build, profiling, `serve-multi`, and measured benchmark documentation.

Hy4 now has a live Windows pooled HTTP smoke on an RX 7900 XTX HIP primary,
Arc Pro B70 SYCL worker and CPU worker. Both workers computed real routes with
the cost model on. A 2K smoke was followed by **128K-configured startup with
automatic chunk selection and 329-token inference**. Neither run was a full
128K-context stress test or benchmark; the primary used `-O1 -DNDEBUG`. The new
CUDA worker was not compiled here, and this path does not provide Hy4 SYCL/Metal
primary integration. See the main guide's Hy4 section for exact counters and limits.

## Mixed pools in Studio

Studio checks each primary for worker support before using it in a mixed
pool. Solo pools keep their original engine. Profiles are scoped to the
pool and model unless you set a profile path. Hy4, Ling, Inkling and
Qwen3.6 workers receive the original model file. Pack-based workers
receive the same prepared pack and native file as the primary.
Only primaries with ranked placement support show the stride option.

### Flash-Next example

For one Flash-Next GGUF model on two cards, select the primary in the pool.
Studio needs the prepared pack next to the model tree, the fork's primary
engine and a worker for the other card. On Windows, a separate
`flash-next-hip/strata-franken.exe` can sit alongside the regular HIP
package. Build it from the fork's `strata` target. Put the Intel worker
in `flash-next-sycl/franken-agent-sycl.exe`. Add the parent folder in Studio.
Keep the runtime library directories for both builds available.

Start with **Default**. When one GPU worker is active and the primary supports
the experiment, **Frequent experts on worker** offers 12.5%, 25% and 50%.
These defer every eighth, fourth or second ranked expert during the primary
fill. The worker takes the highest ranks still available. The percentages
describe the ranking, and actual traffic depends on the prompt and cache sizes.
The HIP and CUDA command line uses `--franken-hot-stride 8`, `4` or `2`.
Omit it or use `0` for the original order.

With the cost model on, the Flash-Next verify path chooses how many distinct
experts to run on each worker. It tries each batch size, including zero, and
minimizes the longest predicted time across the primary, worker and CPU.
A tie sends fewer experts to the worker. This is a decision per worker and
layer. It does not optimize all workers jointly.

The worker reports when the output rows are ready. The primary learns the
cost of packing, communication, compute and copying back the rows. It tracks
CPU compute separately from time spent waiting for file reads. A worker
gets first pick of experts that would need a staged read on the host.
Repeated requests for the same expert stay together. The worker already
holds the weights. Only inputs and results travel for these requests.
Moving weights into a cache is a separate decision.

The engine prints `franken file reads` in ms/MB after observing a staged
miss. This estimate belongs to the session and stays out of saved CPU
profiles. Older workers use the host's completion time. With the cost
model off, all eligible work still goes to the worker.

For a timing experiment, enable `STRATA_VERIFY_PROFILE=1` on both runs.
Add `--franken-primary-timing` on the second run to let the scheduler use
the completed window's mean primary hit time per layer. Profiling changes
the kernel path. Measure normal throughput separately with profiling off.

## Quick Verification Commands

*Platforms: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b></summary>

```sh
# CPU-only unit tests (no GPU required)
cmake -S engine -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF
cmake --build build-cpu --target franken_ipc_test franken_phase2_test franken_phase3_test franken-agent-cpu
./build-cpu/franken_ipc_test
./build-cpu/franken_phase2_test
./build-cpu/franken_phase3_test
python3 -m pytest -v terminal/tests/terminal/test_franken_launcher.py terminal/tests/terminal/test_franken_router.py
```

</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
cmake -S engine -B build-win-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF
cmake --build build-win-cpu --target franken_ipc_test franken_phase2_test franken_phase3_test franken-agent-cpu
.\build-win-cpu\franken_ipc_test.exe
.\build-win-cpu\franken_phase2_test.exe
.\build-win-cpu\franken_phase3_test.exe
python -m pytest -v terminal\tests\terminal\test_franken_launcher.py terminal\tests\terminal\test_franken_router.py
```

</details>

<details>
<summary><b>macOS (zsh / bash)</b></summary>

```sh
cmake -S engine -B build-mac-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF
cmake --build build-mac-cpu --target franken_ipc_test franken_phase2_test franken_phase3_test franken-agent-cpu
./build-mac-cpu/franken_ipc_test
./build-mac-cpu/franken_phase2_test
./build-mac-cpu/franken_phase3_test
python3 -m pytest -v terminal/tests/terminal/test_franken_launcher.py terminal/tests/terminal/test_franken_router.py
```

</details>
