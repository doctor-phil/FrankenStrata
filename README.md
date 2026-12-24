<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## FrankenStrata (Cross-OS Mixed-Vendor Multi-GPU & Multi-Model Router)

FrankenStrata extends Strata (`v0.2.31`, engine `0.1.80`) across **Linux, Windows, and macOS** with:

1. **Process-per-vendor expert tiering (`--franken-agent` / `strata franken`)** so GPUs from different vendors pool VRAM on a single MoE model across all Strata engines (`strata` Flash-Next, `strata` Qwen4 `q4_lite` + Q4S, `strata-ling32`, `strata-inkling`, `strata-q36`, `strata-hy4`). Stock single-vendor Strata behavior stays byte-identical unless `--franken-agent` or `strata franken` is used.
2. **Concurrent multi-vendor model serving (`strata franken serve-multi`)** behind a single OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoint with true parallel execution on disjoint GPUs, automatic GPU-conflict unloading/reloading, and a built-in self-contained web dashboard (`GET /`).
3. **KV-aware Elastic KV → Agent cascade** — when growing context evicts cold experts from primary VRAM (`--kv-grow`), `TierController::on_kv_evict` cascades them into agent GPU VRAM instead of dropping them to host RAM.

### Engine, OS & Hardware Support Summary

| Engine / Binary | Model Families | Linux (HIP / SYCL / CUDA / CPU) | Windows (MSVC + CUDA / HIP / SYCL / CPU) | macOS (Apple Silicon / CPU) |
| --- | --- | --- | --- | --- |
| `strata` (`flash_next`) | Qwen3.8-Flash-Next | **Hardware-verified** (RX 7900 XTX HIP + Arc Pro B70 SYCL) | IPC/launcher **CI-tested** (`windows-latest`); GPU not HW-tested | IPC/launcher **CI-tested** (`macos-latest`); Metal not HW-tested |
| `strata` (`q4_lite` + Q4S) | Qwen4-35B-A3B (`.strata` & GGUF) | **Hardware-verified** (7900 XTX HIP + B70 SYCL, 16/16 exact, `17.50 -> 25.24 tok/s`) | IPC/launcher **CI-tested**; GPU not HW-tested | IPC/launcher **CI-tested**; Metal not HW-tested |
| `strata-ling32` | Ling-3.2-Air (104B MoE) | **Compiled & fixture-verified** (HIP + SYCL + CPU, 12/12 exact) | IPC/launcher **CI-tested**; GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested |
| `strata-inkling` | Inkling-2-Mini (`.strata` v1.1) | **Compiled & live dual-card verified** (7900 XTX HIP + B70 SYCL `serve-multi`) | IPC/launcher **CI-tested**; GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested |
| `strata-q36` | Qwen3.6-35B-A3B / Ornith-1.5 | **Compiled** (HIP + SYCL + CPU); end-to-end GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested |
| `strata-hy4` | Tencent Hy4-Flash | **Compiled** (HIP + CPU); end-to-end GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested | IPC/launcher **CI-tested**; GPU not HW-tested |

### Measured Highlights (RX 7900 XTX 24 GB HIP + Intel Arc Pro B70 32 GB SYCL)

- **Qwen3.8-Flash-Next `UD-IQ4_XS` (55.43 GiB, 24,576 experts):** Mixed 7900 XTX + B70 (dynamic, CM on + `franken-profile`) reaches **52.59 tok/s** decode (**3.42×** Solo 7900 XTX `15.38 tok/s`, **+6.5%** over Solo B70 `49.40 tok/s`) and **223.10 tok/s** prefill (**64/64 exact**).
- **Qwen4-35B-A3B Ultra `.strata` (27 GB, Q4S):** Mixed 7900 XTX + B70 jumps from **17.50 -> 25.24 tok/s** (**+44.2%**, **16/16 exact**, `337/337` rounds, `192/192` async promotes, `0` salvages).
- **Concurrent Dual-Card `strata franken serve-multi` (`Inkling-2-Mini-SQv2-20.strata`, 19 GB):** Simultaneous `/v1/chat/completions` to RX 7900 XTX (`1.10 s`, 98 tok) and Arc Pro B70 (`1.64 s`, 98 tok) behind one endpoint completed in **1.64 s total wall time** (vs `2.74 s` serial sum), with zero-buffering SSE streaming and clean teardown.

### Full-Model Benchmark: Qwen3.8-Flash-Next `UD-IQ4_XS` (55.4 GiB, 24,576 experts)

<p align="center">
  <img src="franken/docs/ud-iq4xs-benchmark.svg" width="900" alt="FrankenStrata full-model decode throughput on Qwen3.8-Flash-Next UD-IQ4_XS (Strata v0.2.23 / engine 0.1.70), sorted descending by decode tok/s">
</p>

Measured with no VRAM caps on an **AMD Ryzen 9 5900XT (64 GB DDR4)** + **AMD RX 7900 XTX 24 GB (`gfx1100`, HIP)** + **Intel Arc Pro B70 32 GB (`bmg-g31`, SYCL AOT)** running `Qwen3.8-Flash-Next UD-IQ4_XS` (`prompt_deadlock_2744.tok`, 2,743 prompt tokens, 64 generated, greedy `--temperature 0`, `--spec 4 --spec-min-p 0.5 --max-context 8192 --prefill 512`, `STRATA_PREFILL_CPU_SHARE=0`, MTP drafter):

| Configuration (`v0.2.23` / engine `0.1.70`) | VRAM Slots (/ 24,576) | Decode tok/s | Prefill tok/s | Delta vs Solo | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **Mixed 7900 XTX + B70** (dynamic, CM on + `franken-profile`) | **20,054 (81.6%)** | **52.59** | **223.10** | **3.42× XTX · +6.5% B70** | **64/64 exact** |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `auto`) | 10,777 (43.9%) | **49.40** | 140.80 | B70 solo baseline | **64/64 exact** |
| Reverse Mixed B70 + 7900 XTX (dynamic, CM on + `franken-profile`) | 20,883 (84.9%) | **46.43** | 130.90 | +10.3% vs rev static | 8/64 prefix* |
| Mixed 7900 XTX + B70 (static / CM off) | 20,047 (81.6%) | **46.13** | **226.44** | **3.00× XTX (+200%)** | **64/64 exact** |
| Reverse Mixed B70 + 7900 XTX (static / CM off) | 20,877 (84.9%) | **42.10** | 143.16 | -14.8% vs B70 solo | **64/64 exact** |
| Solo AMD RX 7900 XTX 24 GB (HIP, `auto`) | 6,472 (26.3%) | **15.38** | 192.22 | XTX solo baseline | Baseline |

On a model too large for either card alone (`55.43 GiB` of experts), **Mixed 7900 XTX + B70 (dynamic, CM on)** places 81.6% of experts in combined GPU VRAM, triples decode speed over Solo 7900 XTX (`15.38 -> 52.59 tok/s`), beats Solo Arc Pro B70 on both decode (**+6.5%**) and prefill (**+58.5%**, `223.10` vs `140.80 tok/s`), and matches solo **64/64** tokens identically. *(*In Reverse dynamic mode, gating mixes HIP and CPU layers and picks `"optimization"` over `"new"` at token 8; Reverse static matches 64/64 exact.)*

### Coder `IQ1_M` Benchmark (`v0.2.22` / engine `0.1.69`, 12,288 experts)

<p align="center">
  <img src="franken/docs/decode-benchmark.svg" width="900" alt="FrankenStrata decode throughput on Qwen3.8-Flash-Next Coder IQ1_M (Strata v0.2.22 / engine 0.1.69), sorted descending by decode tok/s">
</p>

Measured on the same rig running `Qwen3.8-Flash-Next Coder IQ1_M` (`prompt_deadlock_2744.tok`, 2,743 tokens, greedy, `--spec 4 --spec-min-p 0.5 --max-context 8192 --prefill 512`, 64 generated tokens):

| Configuration (`v0.2.22` / engine `0.1.69`) | Decode tok/s | Prefill tok/s | Delta vs Solo Baseline | Salvages |
| --- | ---: | ---: | ---: | ---: |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `12,288/12,288` resident) | **77.03** | 702.46 | — | — |
| Mixed 7900 XTX + B70 (`auto` + 3,200 slots, cost-model on + `franken-profile`) | **76.57** | 938.96 | **+2.6%** vs XTX auto | 0 |
| Mixed 7900 XTX + B70 (`auto` + 3,200 slots, static / cost-model off) | **76.21** | 964.57 | **+2.2%** vs XTX auto | 0 |
| Solo AMD RX 7900 XTX 24 GB (HIP, `auto` = `9,121/12,288` slots) | **74.60** | 965.05 | XTX auto baseline | — |
| Mixed 7900 XTX + B70 (cap `5,000` + `3,000` slots, 3-tier dynamic + cost-model on) | **72.20** | 729.23 | **+9.5%** vs XTX 5k | 0 |
| Mixed 7900 XTX + B70 (cap `5,000` + `3,000` slots, static / cost-model off) | **70.86** | 738.17 | **+7.5%** vs XTX 5k | 0 |
| Solo AMD RX 7900 XTX 24 GB (HIP, `--expert-cache 5000`) | **65.94** | 715.50 | XTX 5k baseline | — |
| Reverse Mixed B70 + 7900 XTX HIP (cap `5,000` + `3,000` slots, 3-tier dynamic + CM on) | **59.09** | 273.49 | **+7.4%** vs B70 5k | 1 |
| Solo Intel Arc Pro B70 32 GB (SYCL AOT, `--expert-cache 5000`) | **55.00** | 273.08 | B70 5k baseline | — |
| Reverse Mixed B70 + 7900 XTX HIP (cap `5,000` + `3,000` slots, static / CM off) | **52.71** | 273.61 | -4.2% vs B70 5k | 2 |

All capped and deterministic (`STRATA_PREFILL_CPU_SHARE=0`) mixed configurations match solo **64/64** tokens identically, and mid-generation `SIGKILL` of the SYCL agent falls back cleanly to host CPU with zero hangs or NaNs.

### Serving Locally: Single Pooled Model (`serve`) or Concurrent Multi-Vendor Router (`serve-multi`)

*Platforms: Linux · Windows · macOS*

<details open>
<summary><b>Linux</b> — Single pooled model (<code>strata franken serve</code>) &amp; concurrent dual-GPU router (<code>strata franken serve-multi</code>)</summary>

```sh
# Single pooled mixed-GPU model (e.g. 7900 XTX + Arc Pro B70 on one 55 GiB model)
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

# Concurrent multi-vendor models behind one endpoint + dashboard (http://127.0.0.1:8080/)
python3 terminal/strata.py franken serve-multi \
  --config franken-models.json --host 127.0.0.1 --port 8080
```

</details>

<details>
<summary><b>Windows (PowerShell)</b> — Single pooled model &amp; concurrent multi-vendor router</summary>

```powershell
# Single pooled mixed-GPU model
python terminal\strata.py franken serve `
  --host 127.0.0.1 --port 8080 `
  --model-name qwen3.8-flash-next-ud-iq4_xs `
  --hw-profile C:\Strata-data\franken-hw-profile.json `
  --cost-model on `
  -- `
  --pack C:\Strata-data\packs\unsloth-ud-iq4_xs `
  --native C:\Strata-data\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf `
  --expert-cache auto --max-context 32768 --kv int8 --prefill 512

# Concurrent multi-vendor router + built-in dashboard (http://127.0.0.1:8080/)
python terminal\strata.py franken serve-multi `
  --config C:\Strata-data\franken-models.json --host 127.0.0.1 --port 8080
```

</details>

<details>
<summary><b>macOS (zsh / bash)</b> — Single pooled model &amp; multi-model router</summary>

```sh
# Inspect detected Apple Silicon / Metal devices
python3 terminal/strata.py franken --plan

# Multi-model router + built-in dashboard (http://127.0.0.1:8080/)
python3 terminal/strata.py franken serve-multi \
  --config ~/Strata-data/franken-models.json --host 127.0.0.1 --port 8080
```

</details>

Connect **GitHub Copilot App (Custom Provider / BYOK)**, **OpenCode**, or **Claude Code** to either `serve` or `serve-multi`:

| Client | Settings |
| --- | --- |
| **GitHub Copilot App** (Custom OpenAI Provider) | **Base URL:** `http://127.0.0.1:8080/v1` · **Model ID:** any model ID from `GET /v1/models` · **API key:** any non-empty placeholder (e.g. `local`), or your `--api-key` |
| **Claude Code** (Anthropic Messages API) | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` · `ANTHROPIC_API_KEY=local` (or your `--api-key`) |
| **OpenCode / OpenAI SDKs** | `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` · `model: <id from /v1/models>` |
| **Built-in Web Dashboard (`serve-multi`)** | Open `http://127.0.0.1:8080/` for live GPU assignment, Load/Unload controls, and direct links to each loaded model's Strata chat UI |

See **[FRANKENSTRATA.md](FRANKENSTRATA.md)** for full Linux / Windows / macOS setup, build instructions for every engine, hardware profiling, Elastic KV cascade, `franken-models.json` schema, and complete measured benchmarks.

## Models

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc, and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0, BF16 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB).

Starts on an 8 GiB graphics card with RAM or SSD overflow, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.42-windows-x64-setup.exe` · `Strata-0.2.42-linux-x86_64.AppImage` · `Strata-0.2.42-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |
| **Mixed-vendor GPUs (AMD HIP + Intel SYCL / CUDA / CPU) · Linux** | [FrankenStrata guide](FRANKENSTRATA.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

