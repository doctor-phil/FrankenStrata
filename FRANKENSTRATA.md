# FrankenStrata

Cross-OS, cross-vendor multi-GPU expert tiering and concurrent multi-model routing for Strata (`v0.2.33` / engine `0.1.83`).

- **Single-model mixed-vendor VRAM pooling (`--franken-agent`, `strata franken`):** One primary engine process dispatches expert rows to standalone per-vendor agent processes over shared memory. Because every GPU runtime (HIP, SYCL, CUDA, Metal, CPU) runs in its own OS process, vendor libraries never share an address space.
- **Concurrent multi-vendor serving (`strata franken serve-multi`):** One OpenAI + Anthropic HTTP endpoint supervises multiple Strata child servers across disjoint or overlapping GPUs, running disjoint models in parallel with zero blocking and automatically draining/swapping on GPU overlap, plus a self-contained web dashboard at `GET /`.
- **Opt-in only:** When `--franken-agent` is omitted, every Strata engine runs its stock single-vendor path unchanged.

## Contents

- [Engine, OS & Hardware Support Matrix](#engine-os--hardware-support-matrix)
- [Architecture](#architecture)
- [1. Prerequisites & Driver Setup (Linux · Windows · macOS)](#1-prerequisites--driver-setup-linux--windows--macos)
- [2. Building Engines, Agents & Boxed Bundles (Linux · Windows · macOS)](#2-building-engines-agents--boxed-bundles-linux--windows--macos)
- [3. Hardware Profiling, Dynamic Controller & Elastic KV Cascade](#3-hardware-profiling-dynamic-controller--elastic-kv-cascade)
- [4. Running: CLI, Single-Model Server & Multi-Model Router (Linux · Windows · macOS)](#4-running-cli-single-model-server--multi-model-router-linux--windows--macos)
- [5. Measured Results](#5-measured-results)
- [6. What Was Tested vs Not Tested](#6-what-was-tested-vs-not-tested)

## Engine, OS & Hardware Support Matrix

| Engine Binary | Agent Binaries (`--engine`) | Model Family & Format | Hardware-Verified | Current CI coverage | Not Yet Hardware-Tested |
| --- | --- | --- | --- | --- | --- |
| `strata` (`flash_next`) | `franken-agent-{sycl,hip,cuda,cpu}` (`flash-next`) | Qwen3.8-Flash-Next (native IQ / canonical `s2`) | Linux RX 7900 XTX HIP + Arc Pro B70 SYCL (forward & reverse, `UD-IQ4_XS` & `Coder IQ1_M`) | Ubuntu, Windows MSVC (IPC/Phase 2/Phase 3 + launcher/router tests) | CUDA GPU, Windows GPU, macOS Metal, canonical `s2` |
| `strata` (`q4_lite` + Q4S) | `franken-agent-{sycl,hip,cuda,cpu}` (`q4-lite`) | Qwen4-35B-A3B (`.strata` Compact/Balanced/Ultra & GGUF) | Linux RX 7900 XTX HIP + Arc Pro B70 SYCL (`Ultra.strata`, 16/16 exact, `17.50 -> 25.24 tok/s`) | Ubuntu, Windows (incl. Elastic KV cascade test) | CUDA GPU, Windows GPU, macOS Metal |
| `strata-ling32` | `franken-agent-ling32-{hip,cuda,sycl,cpu}` (`ling32`) | Ling-3.2-Air (104B MoE, 40×512 `.strata`) | Linux HIP + CPU fixture parity (12/12 exact); HIP + SYCL AOT compiled | Ubuntu, Windows | Full 104B `.strata` live GPU run, CUDA/Windows/macOS GPU |
| `strata-inkling` | `franken-agent-inkling-{hip,sycl,cpu}` (`inkling`) | Inkling-2-Mini (`.strata` v1.1) | Linux RX 7900 XTX HIP + Arc Pro B70 SYCL live concurrent `serve-multi` (`1.64 s` wall vs `2.74 s` serial) | Ubuntu, Windows | Cross-vendor pooled `--franken-agent` live run, CUDA/Windows/macOS GPU |
| `strata-q36` | `franken-agent-q36-{hip,cuda,sycl,cpu}` (`q36`) | Qwen3.6-35B-A3B / Ornith-1.5 (`qwen35moe` GGUF) | HIP + SYCL AOT + CPU binaries compiled & linked | Ubuntu, Windows | Live end-to-end mixed-GPU run |
| `strata-hy4` (HIP/CUDA primary) | `franken-agent-hy4-{hip,cuda,sycl,cpu}` (`hy4`) | Tencent Hy4-Flash (`.strata`, S1.25/S1.5/S2–S6/S8) | Windows RX 7900 XTX HIP primary + B70 SYCL worker + CPU worker: 2K smoke and 128K-configured startup with 329-token inference; actual routes on both workers | Local Windows CPU, HIP and SYCL tests; new CUDA worker not compiled here | Full 128K prompt/KV-growth stress, performance/parity benchmark, CUDA worker, SYCL/Metal primary integration |

## Architecture

- **Cross-OS shared memory & wake layer (`franken/wire/franken_ipc.{hpp,cpp}`):**
  - **Linux:** POSIX `shm_open`/`mmap` (`/dev/shm`) + non-private `SYS_futex` (`FUTEX_WAIT`/`FUTEX_WAKE`) — works transparently across host ↔ Docker containers sharing `-v /dev/shm:/dev/shm`.
  - **Windows (`_WIN32`):** Win32 `CreateFileMappingA`/`OpenFileMappingA`/`MapViewOfFile` (`Local\franken_...`) + bounded spin with named Win32 `Event` (`CreateEventA`/`SetEvent`/`WaitForSingleObject`) + `OVERLAPPED` `ReadFile` for concurrent offset reads.
  - **macOS (`__APPLE__`):** POSIX `shm_open`/`mmap` (enforcing `<= 30`-char shm names for `PSHMNAMLEN`) + bounded spin and POSIX named semaphores / short timed wait.
- **Reusable primary integration (`franken/primary/engine_adapter.hpp`):** Encapsulates `AgentTier` + `TierController` lifecycle (`open_agents`, `dispatch_layer`, `finish_and_salvage`, `on_adapt_round`, `on_kv_evict`) so every Strata engine wires in behind opt-in `--franken-agent` flags.
- **Deterministic pack & single-file identity (`PackIdentity`):** Supports directory packs (`Native`, `Canonical`) and monolithic `.strata` / `.gguf` files (`PackFormat::SingleFile = 2`, file size + header/section FNV-1a fingerprint) across host/container mounts.
- **Row kind `3` concurrent overlap:** Per-layer routing partitions experts into primary VRAM (`0`), PCIe share (`1`), in-process peer (`2`), foreign-vendor agent (`3`), and host CPU (`-1`). Agent experts are excluded from `nmiss` so PCIe share never steals them, and the primary rings each agent's doorbell immediately so primary GPU, foreign GPU(s), and CPU execute in parallel.
- **Phase 3 wire optimizations:** Capability bits (`kCapQ8_1Activations`, `kCapCompactRows`) let the primary pre-quantize activations into canonical `block_q8_1` (36 B per 32 floats, 3.56× smaller than FP32) and return only `kind == 3` rows contiguously. Older peers and CPU agents fall back automatically to FP32 and sparse rows.
- **`Salvaged` CPU safety floor:** Every agent row is recomputable on host CPU. If an agent misses `--franken-deadline-ms` or its 10 ms heartbeat goes stale for 250 ms, the primary atomically transitions the slot to `SlotState::Salvaged`, finishes on CPU, and marks the agent `Dead`. A `SIGKILL`ed or crashed agent never hangs or corrupts generation.

## 1. Prerequisites & Driver Setup (Linux · Windows · macOS)

*Jump to platform: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b></summary>

- **OS & build tools:** Ubuntu 24.04 / 26.04 (or equivalent), `cmake >= 3.24`, `ninja`, `g++` or `clang++` (C++20), Python 3.11+ (`pytest`, `numpy`, `jinja2` for `serve/server.py` and tests).
- **AMD GPU (HIP):** Kernel `amdgpu` driver + either system ROCm or AMD TheRock Python wheels (`rocm-sdk`):
  ```sh
  python3 -m venv .venv && . .venv/bin/activate
  pip install pytest numpy jinja2
  # Optional: TheRock ROCm SDK wheels (no system ROCm install needed)
  pip install --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ rocm[libraries,devel]
  ```
- **Intel Arc GPU (SYCL):** Kernel `xe` / `i915` driver + `libze1` (Level Zero loader) + either Intel oneAPI 2026.1 (`icpx`) natively on host OR Docker image `strata-sycl-dev:latest` (mount `--device /dev/dri -v /dev/shm:/dev/shm`).
- **NVIDIA GPU (CUDA):** NVIDIA driver + CUDA Toolkit 12.8+ / 13.0+.

</details>

<details>
<summary><b>Windows</b></summary>

- **OS & build tools:** Windows 10/11 x64, Visual Studio 2022 (Desktop development with C++ / MSVC C++20), `cmake >= 3.24`, `ninja`, Python 3.11+ (`pip install pytest numpy jinja2`). Run build commands from a **x64 Native Tools Command Prompt** or PowerShell with `VsDevCmd.bat` loaded.
- **NVIDIA GPU (CUDA):** NVIDIA Game Ready / Studio driver + CUDA Toolkit 12.8+.
- **AMD GPU (HIP):** AMD Adrenalin / PRO driver + AMD HIP SDK for Windows (`HIP_PATH` set).
- **Intel Arc GPU (SYCL):** Intel Arc Graphics driver + Intel oneAPI Base Toolkit 2026.1 (`setvars.bat`).
- **GPU discovery:** `franken_launch.py` automatically probes `nvidia-smi`, `strata-device.exe --list-devices`, and Windows CIM (`Win32_VideoController`) fallback.

</details>

<details>
<summary><b>macOS</b></summary>

- **OS & build tools:** macOS 14+ (Apple Silicon recommended), Xcode Command Line Tools (`xcode-select --install`), `cmake >= 3.24`, `ninja`, Python 3.11+:
  ```sh
  brew install cmake ninja python
  python3 -m venv .venv && source .venv/bin/activate
  pip install pytest numpy jinja2
  ```
- **GPU discovery:** `franken_launch.py` discovers Apple Silicon Metal GPUs via `system_profiler SPDisplaysDataType`.
- **Note on IPC naming:** macOS caps POSIX shared memory names (`PSHMNAMLEN`) at 31 bytes; `franken_ipc` enforces `<= 30`-character shm names automatically.

</details>

## 2. Building Engines, Agents & Boxed Bundles (Linux · Windows · macOS)

*Jump to platform: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b></summary>

#### A. Main HIP build (`strata` Flash-Next, `strata-q36`, `strata-inkling`, `strata-hy4`, `strata-ling32`, agents, profiler & C++ tests)
```sh
ROCM_ROOT="$(rocm-sdk path --root)"   # or /opt/rocm
export ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT"
export PATH="$ROCM_ROOT/bin:$ROCM_ROOT/llvm/bin:$PATH"

cmake -S engine -B build-hip-franken -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/llvm/bin/clang++"

cmake --build build-hip-franken --target \
  strata franken-agent-hip franken-agent-cpu franken-profile \
  strata-q36 franken-agent-q36-hip franken-agent-q36-cpu \
  strata-inkling franken-agent-inkling-hip franken-agent-inkling-cpu \
  strata-hy4 franken-agent-hy4-hip franken-agent-hy4-cpu \
  strata-ling32 franken-agent-ling32-hip franken-agent-ling32-cpu \
  franken_ipc_test franken_phase2_test franken_phase3_test \
  -j"$(nproc)"
```

#### B. Qwen4-35B-A3B (`q4_lite` + Q4S `.strata`) HIP build
```sh
cmake -S engine -B build-hip-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/llvm/bin/clang++"

cmake --build build-hip-q4lite --target \
  strata franken-agent-hip franken-agent-cpu franken-profile -j"$(nproc)"
```

#### C. Intel Arc SYCL AOT build (`bmg-g31` B70, native oneAPI or Docker `strata-sycl-dev:latest`)
```sh
# Flash-Next + Q36 SYCL AOT agents
docker run --rm --device /dev/dri -v "$PWD:/src" -w /src strata-sycl-dev:latest '
  cmake -S engine/sycl -B build-sycl-franken -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DSTRATA_SYCL_AOT=bmg-g31
  cmake --build build-sycl-franken --target \
    strata franken-agent-sycl franken-agent-q36-sycl franken-profile -j$(nproc)
'

# Qwen4 q4_lite + Q4S SYCL AOT agent
docker run --rm --device /dev/dri -v "$PWD:/src" -w /src strata-sycl-dev:latest '
  cmake -S engine/sycl -B build-sycl-q4lite -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_SYCL_AOT=bmg-g31
  cmake --build build-sycl-q4lite --target strata franken-agent-sycl -j$(nproc)
'

# Inkling-2-Mini SYCL build (use spir64 if IGC hits SmallVector on AOT)
docker run --rm --device /dev/dri -v "$PWD:/src" -w /src strata-sycl-dev:latest '
  cmake -S engine/src/inkling2 -B build-inkling-sycl -G Ninja \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_SYCL=ON \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_SYCL_TARGETS=spir64
  cmake --build build-inkling-sycl --target \
    strata-inkling franken-agent-inkling-sycl franken-agent-inkling-cpu -j$(nproc)
'
```

#### D. CPU-only tests & self-contained boxed Linux bundle (`package_franken.py`)
```sh
# Run all C++ & Python unit tests
./build-hip-franken/franken_ipc_test
./build-hip-franken/franken_phase2_test
./build-hip-franken/franken_phase3_test
python3 -m pytest -v terminal/tests/terminal/test_franken_launcher.py terminal/tests/terminal/test_franken_router.py

# Stage self-contained bundle (RUNPATH $ORIGIN, verified by binary_deps.py)
tools/packaging/build_franken_linux.sh
# Or package already-built build-hip-franken/ and build-sycl-franken/:
SKIP_BUILD=1 OUT=dist/frankenstrata-linux-x86_64 tools/packaging/build_franken_linux.sh
env -i PATH=/usr/bin:/bin ./dist/frankenstrata-linux-x86_64/franken-strata --plan
```

</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

#### A. CPU-only IPC / controller / conformance build (verified in CI on `windows-latest`)
```powershell
cmake -S engine -B build-win-cpu -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF

cmake --build build-win-cpu --target `
  franken_ipc_test franken_phase2_test franken_phase3_test franken-agent-cpu

.\build-win-cpu\franken_ipc_test.exe
.\build-win-cpu\franken_phase2_test.exe
.\build-win-cpu\franken_phase3_test.exe
python -m pytest -v terminal\tests\terminal\test_franken_launcher.py terminal\tests\terminal\test_franken_router.py
```

#### B. GPU builds (CUDA / HIP / SYCL)
```powershell
# NVIDIA CUDA primary + agents (Flash-Next; add -DSTRATA_GEOMETRY=q4_lite for Qwen4)
cmake -S engine -B build-win-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON
cmake --build build-win-cuda --target `
  strata franken-agent-cuda franken-agent-cpu franken-profile `
  strata-q36 franken-agent-q36-cuda strata-inkling strata-hy4 strata-ling32

# Intel Arc SYCL agent (from Intel oneAPI command prompt)
cmake -S engine\sycl -B build-win-sycl -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icx -DSTRATA_SYCL_AOT=bmg-g31
cmake --build build-win-sycl --target strata franken-agent-sycl franken-agent-q36-sycl
```

*Note: Windows C++ IPC, Phase 2/3 tests, and launcher/router tests run in CI on `windows-latest`; multi-vendor GPU inference on Windows has not yet been hardware-benchmarked.*

</details>

<details>
<summary><b>macOS (zsh / bash)</b></summary>

```sh
# Local CPU-only IPC / controller / conformance build
cmake -S engine -B build-mac-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF

cmake --build build-mac-cpu --target \
  franken_ipc_test franken_phase2_test franken_phase3_test franken-agent-cpu

./build-mac-cpu/franken_ipc_test
./build-mac-cpu/franken_phase2_test
./build-mac-cpu/franken_phase3_test
python3 -m pytest -v terminal/tests/terminal/test_franken_launcher.py terminal/tests/terminal/test_franken_router.py
```

Run the macOS tests locally. For Metal builds, see [docs/MAC.md](docs/MAC.md). Cross-process multi-GPU Metal tiering has not yet been hardware-benchmarked.

</details>

## 3. Hardware Profiling, Dynamic Controller & Elastic KV Cascade

### Separate Intel pools in Studio

For Hy4 SQ-64, SQ-96 or SQ-128, assign one Intel GPU and leave **+ CPU Worker**
off. The standalone runner manages its own CPU experts. To build it on Windows,
open a Visual Studio x64 developer shell with Intel oneAPI on the path.

```powershell
cmake -S franken/agent/hy4 -B build-hy4-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DHY4_AGENT_BACKEND=sycl
cmake --build build-hy4-sycl --target strata-hy4-sycl
```

Studio scans this build directory. For an installed engine, add its directory
in **Folders** and rescan. The Intel worker alone cannot start a pool.
For Flash-Next, keep the prepared pack under `packs/<model-folder>` next to
`models/<model-folder>` in the Strata data directory. Studio uses Strata's
Intel launch settings and the pack's tokenizer.

### Hy4 mixed-vendor workers

Hy4's HIP/CUDA primary can use Intel SYCL, AMD HIP, NVIDIA CUDA and CPU expert
workers together. Each worker reads the same transformer `.strata` file. It does
not load the Engram shard. GPU workers keep quantized expert bodies in device
memory and execute Hy4 GPU kernels. CPU workers use the S_K CPU kernels.

The worker-only project does not build the main Flash-Next engine or require
oneMKL. Build each GPU runtime separately. Examples below use PowerShell in a
compiler-configured terminal; on Windows, initialize the Visual Studio developer
environment too. Intel's compiler runtime `bin` and `lib` directories must be on
`PATH` and `LIB`.

```powershell
# Intel oneAPI DPC++ (icx on Windows, icpx on Linux).
cmake -S franken\agent\hy4 -B build-hy4-sycl -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx `
  -DHY4_AGENT_BACKEND=sycl
cmake --build build-hy4-sycl
ctest --test-dir build-hy4-sycl --output-on-failure

# HIP primary and HIP/CPU workers. Use ROCm's clang and clang++ for C/C++/HIP
# on Windows; do not mix the GNU-style HIP driver with cl.exe in one project.
cmake -S engine\src\hy4flash\run -B build-hy4-hip -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_HY4_BACKEND=hip `
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_HIP_COMPILER=clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 `
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$env:HIP_PATH" "-DCMAKE_PREFIX_PATH=$env:HIP_PATH"
cmake --build build-hy4-hip

# The smaller worker project also runs synthetic HIP kernel/IPC tests.
cmake -S franken\agent\hy4 -B build-hy4-hip-tests -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DHY4_AGENT_BACKEND=hip `
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_HIP_COMPILER=clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 `
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$env:HIP_PATH"
cmake --build build-hy4-hip-tests
ctest --test-dir build-hy4-hip-tests --output-on-failure
```

For CPU-only workers, omit `HY4_AGENT_BACKEND` and use the system C++ compiler.
For CUDA workers, use `-DHY4_AGENT_BACKEND=cuda` with a CUDA compiler supporting
C++20. The standalone primary keeps CUDA as its default backend.

Start the workers before the primary, using unique matching shared-memory names:

```powershell
# Separate terminals. --device is the index within that worker's GPU runtime.
.\build-hy4-sycl\franken-agent-hy4-sycl.exe --shm hy4_intel `
  --model D:\models\Hy4-Flash-SQ-64.strata --device 0 --reserve-mib 1024 --wait-ms 300000
.\build-hy4-hip\franken-agent-hy4-cpu.exe --shm hy4_cpu `
  --model D:\models\Hy4-Flash-SQ-64.strata --slots 128 --threads 4 --wait-ms 300000

.\build-hy4-hip\strata-hy4.exe --serve --model D:\models\Hy4-Flash-SQ-64.strata `
  --engram D:\models\Hy4-Flash-Engram-Q8.strata --engram-cache-mib 512 `
  --gpu 0 --ctx 2048 --chunk 32 --draft off --ram-experts-gb 8 `
  --franken-agent hy4_intel --franken-agent hy4_cpu,slots=128
```

These are engine line-protocol commands, not an HTTP server. The existing
`strata franken serve --engine hy4 --primary hip:0` launcher can start workers
for an HTTP wrapper. Both `--serve` and offline generation use the same agent
initialization.

When serving, worker stderr is saved beside the engine log in
`<engine-log>.agents` (or `franken.log_dir`). A worker that exits during startup
fails the load with its exit code and log tail; a missing Windows DLL is called
out explicitly. Workers inherit the parent environment plus the run config's
`env`, with per-agent `env` overrides. Hy4 workers wait up to 300 seconds for the
primary's shared memory; `franken.wait_ms` sets a different limit for slower loads.

The memory caps above are examples, not measured fit recommendations. Inspect
available RAM/VRAM before starting. The primary retains host or SSD access to
every offloaded expert for deadline/worker-failure salvage. CPU worker memory is
additional, not shared with the primary. Keep Engram SSD-backed with its bounded
row cache; do not copy the full shard into RAM on a 64 GiB host.

With agents enabled, prefill is split into eight-token IPC windows and bypasses
the primary's static full-layer streaming tables to avoid duplicate evaluation.
Decode/verify, online CPU/agent timings, dynamic promotions/demotions, primary
deduplication and elastic-cache eviction use the common tier controller.
Workers warm their kernels before OPEN_ACK. Only FP32 activations are negotiated;
compact output rows are supported. Router weights are applied once by the primary.
GPU FP16 activation math is not promised bit-identical to CPU Q8 activation math.
No-agent execution retains the original streaming and kernel choices.

Local validation on Windows used IntelLLVM 2026.1.1 and portable ROCm
7.14.0a20260612, with an Arc Pro B70 and RX 7900 XTX. Synthetic tests exercise all
eight S_K codes, numerical outputs, sparse/compact rows, bounds rejection,
slot reuse and the IPC OPEN/PROMOTE/DEMOTE lifecycle. The full-model smoke below
is separate from these fixture tests. No new CUDA or macOS GPU test is claimed.

#### Windows pooled Hy4 smoke (2K and 128K configured, not a benchmark)

A local Windows run on 2026-12-16 used an AMD Ryzen 9 5900XT, RX 7900 XTX 24 GB
HIP primary, Intel Arc Pro B70 32 GB SYCL worker and a 128-slot CPU worker.
The installed engine served `Hy4-Flash-SQ-64.strata` with its Engram-Q8 shard
through the pooled HTTP router. Settings were `--ctx 2048 --chunk 32 --draft off
--ram-experts-gb 8 --engram-cache-mib 512`, FP16 KV and cost model **on**.
The native HIP primary was compiled with `-O1 -DNDEBUG`.

The model replied `hello` to a short request and `4` to the arithmetic request
after an 89-token prompt spanning multiple prefill chunks. Graceful HTTP
`/v1/unload` produced these worker exit counters:

| Worker | Resident slots | Computed rounds | Computed entries | Compact rounds | Async promotions completed | Salvaged before claim/commit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Intel B70 SYCL | 8,870 | 738 | 30,219 | 738 | 1,346 | 0/0 |
| CPU | 128 | 38 | 87 | 38 | 130 | 0/0 |

These are real dispatched routes, not just attachment or OPEN warmup: warmup
does not increment the computed counters. Both workers returned compact rows
with no worker-side salvage in this run. This does not test a worker crash or
deadline salvage, and it is not a solo-versus-pooled speed or token-parity
comparison. Do not treat the short replies as a throughput benchmark.

The same installation then passed a production-settings smoke with
`--ctx 131072` and **no forced `--chunk`**. Metrics reported `max_context=131072`
and the native planner selected chunk 4096. Startup logged FP16 KV with
`init 16384 / ctx 131072`. The short request again returned `hello`; a 329-token
arithmetic prompt returned `4`. Both workers again performed real routes:

| Worker | Computed rounds | Computed entries | Compact rounds | Async promotions completed | Salvaged before claim/commit |
| --- | ---: | ---: | ---: | ---: | --- |
| Intel B70 SYCL | 1,862 | 95,810 | 1,862 | 623 | 0/0 |
| CPU | 52 | 128 | 52 | 166 | 0/0 |

This validates **128K-configured startup and 329-token inference** (verified
via the engine log and `<engine-log>.agents/franken-agent-*.log` exit counters),
not a full 128K prompt, KV-growth stress test or benchmark.

For a single 24 GB primary, `--ctx 131072` keeps the engine's elastic-KV startup
policy: the planner initially reserves 16,384 positions and grows as needed.
No extra setup flag is required. This assumes no `HY4_KV_NO_GROW` or forced KV
sizing/placement override, and no native same-runtime `--gpus` peers. Franken workers
do not make that native peer list multi-GPU. A 128K context limit is not evidence
that a 128K prompt or its KV growth has been tested on this rig.

### Optional Hardware Profiler (`franken-profile`)

`franken-profile` measures your machine once and writes `franken-hw-profile.json`:

- **Host CPU/RAM:** Benchmarks `strata_kernels_cpu` over a cold-DRAM working set larger than L3 cache (`>= 128 MiB`, 65+ distinct expert blobs) across batch sizes `1, 2, 4, 8`. Without `--pack`, falls back to AVX-2-safe synthetic native IQ blobs.
- **Foreign agents:** Connects over shared memory, warms kernels during `OPEN`, times 16 RAM-warm `DEMOTE`+`PROMOTE` round-trips for PCIe H2D bandwidth (`pcie_h2d_gbps`), and fits `T_agent(n) = a_ipc + b * n`.
- **Tier plan (`recommend_tier_plan`):** Picks the fastest primary GPU, ranks agent tiers, computes slot budgets and minimum-entry thresholds, and prints recommended flags.

```sh
# Linux / macOS (on Windows use .\build-win-cuda\franken-profile.exe)
./build-hip-franken/franken-profile \
  --pack /path/to/Strata-data/packs/unsloth-ud-iq4_xs \
  --native /path/to/Strata-data/models/unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  --agent /franken_prof0 \
  --out franken-hw-profile.json
```

### Dynamic Multi-Tier Controller (`TierController`)

Active whenever `--franken-agent` is set:

- **Fast path (per layer, `--franken-cost-model on|off`):** Fits per-agent `T_agent(n)` and `T_cpu(n)` via exponentially weighted least squares keyed on distinct experts (seeded from `--franken-profile`). Agents warm every resident format during `OPEN`, and `LinearLatencyModel::observe()` Huber-clamps transient `>3×` spikes. If routing a tiny miss count to an agent would increase `max(T_primary, T_agent, T_cpu)`, those entries run on CPU for that layer (with a probe every 16 gated rounds).
- **Slow path (every `--adapt-every` rounds, `--franken-adapt-swaps N`):**
  - Immediately sends `DEMOTE` if the primary adopts an expert held by an agent (strict disjointness).
  - Cascades primary-evicted experts into Tier 1..N agents when warmer than the agent's coldest slot.
  - Promotes hot CPU misses into agent VRAM only when both hysteresis and the economic break-even gate hold: `(h_in - h_out) * H_eff * (w_src - w_m) > kappa * C_move_ms`.
  - Runs `PROMOTE` reads and H2D transfers asynchronously on a background worker + separate copy queue (Level Zero copy engine on Intel Battlemage; non-blocking refill stream on HIP/CUDA).

### KV-Aware Budgeting & Elastic KV → Agent Cascade

When running long contexts (for example Qwen4-35B-A3B up to 1M tokens with `--kv-grow` / elastic KV), growing the KV cache evicts cold Tier-0 experts out of primary VRAM. In `engine/src/program/generate.cpp`, every expert evicted by `KvElastic` / elastic KV growth is forwarded directly into `TierController::on_kv_evict(...)`, which queues an asynchronous `PROMOTE` into free or colder Agent GPU VRAM instead of dropping the expert all the way to host RAM/SSD. Disjoint residency invariants (`Primary ∩ Agent == ∅`) are preserved automatically and covered by `test_elastic_kv_eviction_cascade` in `franken_phase2_test`.

## 4. Running: CLI, Single-Model Server & Multi-Model Router (Linux · Windows · macOS)

### 4.1 CLI Generation & Single-Model Pooled Server (`strata franken` / `strata franken serve`)

Pass `--engine auto|flash-next|q4-lite|ling32|inkling|q36|hy4` to select the engine family explicitly (or let `auto` detect from model path/flags).

*Jump to platform: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b></summary>

```sh
# 1. Inspect detected GPUs and planned tiers (changes nothing)
python3 terminal/strata.py franken --plan

# 2. One-shot mixed-GPU CLI generation (auto-supervises agents and cleans /dev/shm on exit)
python3 terminal/strata.py franken --profile --engine flash-next -- \
  --pack /path/to/Strata-data/packs/coder-iq1_m \
  --native /path/to/Strata-data/models/coder-IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --mtp /path/to/Strata-data/mtp/rt \
  --expert-profile terminal/data/expert-profile-coder-2026-11-04.bin \
  --expert-cache auto --prefill 512 --spec 4 --spec-min-p 0.5 --max-context 8192 \
  --tokens-file engine/sycl/tools/data/prompt_deadlock_2744.tok --max-new 64
# Pass --docker-sycl if Intel Level-Zero runs inside strata-sycl-dev:latest.

# 3. Single pooled model over OpenAI + Anthropic HTTP API
python3 terminal/strata.py franken serve \
  --host 127.0.0.1 --port 8080 \
  --model-name qwen3.8-flash-next-ud-iq4_xs \
  --hw-profile /path/to/Strata-data/franken-hw-profile-ud-iq4xs.json \
  --cost-model on \
  -- \
  --pack /path/to/Strata-data/packs/unsloth-ud-iq4_xs \
  --native /path/to/Strata-data/models/unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  --expert-cache auto --expert-profile terminal/data/expert-profile.bin \
  --resident-budget-gib 43 --mtp /path/to/Strata-data/mtp/rt \
  --spec 4 --spec-min-p 0.5 --max-context 32768 --kv int8 --prefill 512
```

</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
# 1. Inspect detected GPUs and planned tiers
python terminal\strata.py franken --plan

# 2. One-shot mixed-GPU CLI generation
python terminal\strata.py franken --engine q4-lite -- `
  --native C:\Strata-data\models\qwen4\Qwen4-35B-A3B.gguf `
  --expert-cache auto --max-context 8192 --tokens "1,2,3" --max-new 64

# 3. Single pooled model over OpenAI + Anthropic HTTP API
python terminal\strata.py franken serve `
  --host 127.0.0.1 --port 8080 `
  --model-name qwen3.8-flash-next `
  --hw-profile C:\Strata-data\franken-hw-profile.json `
  --cost-model on `
  -- `
  --pack C:\Strata-data\packs\unsloth-ud-iq4_xs `
  --native C:\Strata-data\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf `
  --expert-cache auto --max-context 32768 --kv int8 --prefill 512
```

</details>

<details>
<summary><b>macOS (zsh / bash)</b></summary>

```sh
# Inspect detected Apple Metal devices
python3 terminal/strata.py franken --plan

# Serve a model via the unified launcher
python3 terminal/strata.py franken serve \
  --host 127.0.0.1 --port 8080 \
  --model-name qwen4-35b-a3b \
  -- \
  --native ~/Strata-data/models/qwen4/Qwen4-35B-A3B.gguf \
  --max-context 16384
```

</details>

### 4.2 Concurrent Multi-Vendor Router (`strata franken serve-multi`)

`strata franken serve-multi` supervises `N` independent child servers (each on an internal loopback port) behind a single multi-threaded OpenAI + Anthropic HTTP server (`ThreadingHTTPServer`).

- **Disjoint GPUs run concurrently:** Requests to `hip:0` and `sycl:0` execute in parallel with zero GPU blocking.
- **Overlapping GPUs auto-swap cleanly:** Each model declares its `gpus` list (e.g. `["hip:0"]`, `["sycl:0"]`, or `["hip:0", "sycl:0"]` for a pooled FrankenStrata model). Requesting or loading a model whose `gpus` overlap an active model drains in-flight requests (up to `--swap-timeout`), unloads the conflicting model(s), starts the target, and cleans up all child processes, agents, and `/dev/shm` segments on `SIGINT`/`SIGTERM`.
- **Unified API & Control Endpoints:**
  - `GET /v1/models` — merged list of all configured models with `gpus`, `loaded`, `state`, and `busy` fields.
  - `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages` — inspects `"model"`, ensures it is loaded, and streams zero-buffering SSE pass-through (with client-disconnect propagation).
  - `GET /health` and `GET /v1/status` — aggregated router + per-model status JSON.
  - `POST /v1/models/{id}/load` and `POST /v1/models/{id}/unload` — explicit one-click model load/unload.
  - `GET /` — self-contained HTML/JS status & model-management dashboard (zero external CDN dependencies) with live status polling, Load/Unload buttons, and direct `/proxy/{id}/` links to each loaded model's Strata web chat UI.

#### Example `franken-models.json`

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "swap_timeout_s": 30,
  "models": [
    {
      "id": "inkling-2-mini-hip",
      "name": "Inkling-2-Mini SQv2-20 (RX 7900 XTX)",
      "gpus": ["hip:0"],
      "backend": "hip",
      "preload": true,
      "startup_timeout_s": 120,
      "command": [
        "python3", "terminal/serve/server.py",
        "--engine", "strata",
        "--config", "/path/to/inkling_hip.json",
        "--host", "127.0.0.1", "--port", "{port}", "--no-api-key"
      ]
    },
    {
      "id": "qwen4-ultra-sycl",
      "name": "Qwen4-35B-A3B Ultra (Arc Pro B70)",
      "gpus": ["sycl:0"],
      "backend": "sycl",
      "preload": true,
      "startup_timeout_s": 180,
      "command": [
        "python3", "terminal/serve/server.py",
        "--engine", "strata",
        "--config", "/path/to/qwen4_sycl.json",
        "--host", "127.0.0.1", "--port", "{port}", "--no-api-key"
      ]
    },
    {
      "id": "flash-next-pooled",
      "name": "Qwen3.8-Flash-Next UD-IQ4_XS (Pooled 7900 XTX + B70)",
      "gpus": ["hip:0", "sycl:0"],
      "backend": "hip+sycl",
      "preload": false,
      "startup_timeout_s": 240,
      "command": [
        "python3", "terminal/strata.py", "franken", "serve",
        "--host", "127.0.0.1", "--port", "{port}",
        "--model-name", "flash-next-pooled",
        "--hw-profile", "/path/to/franken-hw-profile-ud-iq4xs.json",
        "--cost-model", "on", "--no-api-key",
        "--",
        "--pack", "/path/to/packs/unsloth-ud-iq4_xs",
        "--native", "/path/to/models/unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
        "--expert-cache", "auto", "--max-context", "32768", "--kv", "int8"
      ]
    }
  ]
}
```

#### Launch `serve-multi`

*Jump to platform: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b></summary>

```sh
python3 terminal/strata.py franken serve-multi \
  --config franken-models.json --host 127.0.0.1 --port 8080

# Open dashboard in browser: http://127.0.0.1:8080/
# Control API examples:
curl -s http://127.0.0.1:8080/v1/models
curl -s -X POST http://127.0.0.1:8080/v1/models/flash-next-pooled/load
curl -s -X POST http://127.0.0.1:8080/v1/models/flash-next-pooled/unload
```

</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python terminal\strata.py franken serve-multi `
  --config C:\Strata-data\franken-models.json --host 127.0.0.1 --port 8080

# Dashboard: http://127.0.0.1:8080/
Invoke-RestMethod http://127.0.0.1:8080/v1/models
Invoke-RestMethod -Method Post http://127.0.0.1:8080/v1/models/flash-next-pooled/load
Invoke-RestMethod -Method Post http://127.0.0.1:8080/v1/models/flash-next-pooled/unload
```

</details>

<details>
<summary><b>macOS (zsh / bash)</b></summary>

```sh
python3 terminal/strata.py franken serve-multi \
  --config ~/Strata-data/franken-models.json --host 127.0.0.1 --port 8080

# Dashboard: http://127.0.0.1:8080/
curl -s http://127.0.0.1:8080/v1/models
```

</details>

### 4.2.1 FrankenStrata Studio & Cross-OS Installers (`strata franken app`)

For an interactive pool builder across **Windows**, **Linux (Ubuntu)**, and **macOS**, run `python terminal/strata.py franken app` or install a desktop shortcut / app bundle with the zero-admin scripts in **[franken/install/](franken/install/README.md)**:

- **Windows:** `powershell -ExecutionPolicy Bypass -File franken\install\install_windows.ps1` (or double-click `franken\install\install_windows.cmd`)
- **Linux (Ubuntu/Debian/Fedora/Arch):** `sh franken/install/install_linux.sh`
- **macOS (Apple Silicon):** `sh franken/install/install_macos.sh`

Studio lets you group GPUs into pools and set a **RAM safety budget**
(`--ram-limit-pct`, default 75%). With `ram_hard_cap` enabled, reaching that
percentage of total physical system RAM stops the router's managed pools,
including active requests. The error appears in pool status and the Studio
banner. Automatic reload stays blocked until the router is relaunched.

This is a sampled emergency cutoff, not an OS-enforced global memory cap.
Windows working-set limits do not include all driver memory, and GPU allocations
can move into system RAM while idle. A Windows B70 capture reproduced this with
no browser or inference: dedicated GPU residency fell as host RAM grew.
Neither smaller display-GPU allocations nor short successful chat tests prove
idle stability. Other apps can also consume RAM, and sampling may briefly
overshoot the budget. The stop protects headroom; it does not repair driver
eviction or promise unchanged performance. Configs without `ram_limit_pct`
retain their previous stop behavior.

### 4.3 Connecting Clients (Copilot App, Claude Code, OpenCode)

- **GitHub Copilot App (Custom OpenAI Provider / BYOK):** Base URL `http://127.0.0.1:8080/v1`, Model ID `<id from GET /v1/models>` (e.g. `inkling-2-mini-hip`, `qwen4-ultra-sycl`, or `flash-next-pooled`), API key `local` (or your `--api-key`).
- **Claude Code:** `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` and `ANTHROPIC_API_KEY=local` (or your `--api-key`).
- **OpenCode / OpenAI SDKs:** `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` and `model: <id>`.

### Opt-in `serve` Integration (Manual Config JSON)

Add a `"franken"` block to a single-model Strata run config JSON to supervise mixed-vendor agents directly under `terminal/serve/server.py`:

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

## 5. Measured Results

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

### Live Qwen4-35B-A3B Ultra (`.strata` Q4S) & Concurrent Dual-Card `serve-multi` (`v0.2.31` / Engine `0.1.80`)

Measured on the same **Ryzen 9 5900XT + AMD RX 7900 XTX 24 GB (`hip:0`) + Intel Arc Pro B70 32 GB (`sycl:0`)** rig:

- **Qwen4-35B-A3B Ultra `.strata` (27 GB, Q4S) pooled across 7900 XTX HIP + B70 SYCL:** Solo 7900 XTX `17.50 tok/s` → Mixed 7900 XTX + B70 **`25.24 tok/s`** (**+44.2%**), **16/16 exact token parity**, `337/337` rounds, `192/192` async promotes, `0` salvages.
- **`strata-ling32` fixture parity (`Ling-3.2-Air` format):** HIP primary + CPU agent matched **12/12 exact** tokens.
- **Live concurrent dual-card `strata franken serve-multi` (`Inkling-2-Mini-SQv2-20.strata`, 19 GB, port `18080`):**
  - `inkling-2-mini-hip` on RX 7900 XTX (`hip:0`): `1.10 s` for 98 completion tokens (`~89 tok/s`).
  - `inkling-2-mini-sycl` on Arc Pro B70 (`sycl:0`): `1.64 s` for 98 completion tokens (`~60 tok/s`).
  - **Simultaneous wall time:** **`1.64 s`** (`== max(1.10, 1.64)`, vs `2.74 s` serial sum) — zero cross-GPU serialization. Verified `GET /` dashboard, `GET /v1/models`, zero-buffering SSE pass-through (22 data events + `[DONE]`), `POST /v1/models/{id}/unload`, and clean `SIGTERM` teardown (`rc=0`, 0 leftover processes, 0 `/dev/shm/franken*` files).

## 6. What Was Tested vs Not Tested

On relevant changes, Checks runs the cleanroom check, the app install gate on Linux and Windows, the Linux host checks and the Windows CPU build. For the full Linux and Windows suites, choose **Actions > Checks > Run workflow**. Config snapshot, Docs and Metal build are also available on demand.

- **Tested:**
  - [FrankenStrata CI](.github/workflows/franken-ci.yml) runs IPC, Phase 2, Phase 3, launcher, router and app tests on Ubuntu and Windows.
  - HIP (`gfx1100`) & SYCL (`bmg-g31` / `spir64`) builds verified for `strata` (`flash_next` & `q4_lite`), `strata-ling32`, `strata-inkling`, `strata-q36`, `strata-hy4`, `franken-profile`, and all `franken-agent-*` binaries.
  - New Windows Hy4 validation: standalone HIP primary compiled and linked;
    CPU/SYCL and CPU/HIP worker projects each passed five CTests, including
    the three shared IPC/controller suites and actual B70/XTX numerical/IPC
    fixture tests. The launcher test file passed 13 tests. This primary build
    used `-O1 -DNDEBUG` for compile validation, not throughput measurement.
  - Live Windows Hy4 pooled HTTP smoke on RX 7900 XTX + Arc Pro B70 + CPU:
    initial 2K smoke with 31-/89-token prompts, then 128K-configured startup
    with automatic chunk selection and 31-/329-token inference. Both runs had
    correct short replies, real computed routes on both workers, compact rows,
    asynchronous promotions and graceful unload. See the Hy4 smoke section;
    no full 128K prompt or stress test is claimed.
  - Live HTTP API smoke test via `strata franken serve` (`UD-IQ4_XS`, 32k context) and live concurrent dual-card `strata franken serve-multi` (`Inkling-2-Mini-SQv2-20.strata` on 7900 XTX + B70 simultaneously).
  - Live mixed-GPU inference on RX 7900 XTX + Arc Pro B70 for `Qwen3.8-Flash-Next UD-IQ4_XS`, `Coder IQ1_M`, and `Qwen4-35B-A3B Ultra.strata`, plus mid-generation `SIGKILL` drill and boxed Linux bundle (`binary_deps.py` + `env -i`).
- **Not tested:**
  - NVIDIA CUDA GPU hardware (`franken-agent-cuda` compiles in CI `CUDA 12.9` / `CUDA 13.0` jobs; this rig has no NVIDIA GPU).
  - macOS full-model mixed-GPU expert pooling, and Windows mixed-GPU pooling
    for families other than the Hy4 smoke above. The throughput benchmark
    figures above are Linux measurements; no Windows pooling speedup is claimed.
  - Hy4 full 128K-prompt/KV-growth stress tests or performance/parity benchmarks.
  - The Hy4 CUDA worker and mixed-vendor pooling with a SYCL or Metal primary.
  - End-to-end live mixed-GPU runs on `strata-q36`, full 104B `Ling-3.2-Air`, and canonical `s2` packs.

## Files & Design

- `franken/` — wire protocol, IPC, CPU/SYCL/HIP/CUDA agents, `AgentTier`, hardware profiler, `TierController`, launcher, decode chart SVG, and unit tests (see [franken/README.md](franken/README.md)).
- `tools/packaging/build_franken_linux.sh` and `tools/packaging/package_franken.py` — self-contained Linux bundle builder and ELF dependency verifier.
- Full design notes: `~/workspace/research_notes/strata-multi-gpu-recon/DESIGN.md` and `REPORT.md`.
