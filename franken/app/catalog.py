#!/usr/bin/env python3
"""All-Strata-supported model catalog, multi-pool hardware fit rules, and cross-OS local discovery.

Covers every model family supported by Strata & FrankenStrata (even models not yet
downloaded to the current machine), follows the provider recommendation policy
(ISTA-DASLab -> Unsloth -> Gyro -> others), evaluates fit against arbitrary
1..N GPU (+ optional CPU) hardware pools across Windows, Linux, and macOS, and
discovers locally downloaded model files and engine binaries without hardcoded paths.
"""

from __future__ import annotations

import json
import mmap
import os
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3


FAMILY_CONTEXTS: dict[str, tuple[int, ...]] = {
    "qwen4": (8192, 32768, 65536, 131072, 262144, 524288, 1048576),
    "inkling": (8192, 32768, 65536, 131072, 262144),
    "hy4": (8192, 32768, 65536, 131072),
    "flash-next": (8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288),
    "ling32": (8192, 32768, 65536, 131072, 262144),
    "qwen36": (8192, 32768, 65536, 131072, 262144),
    "ornith": (8192, 32768, 65536, 131072, 262144),
}


@dataclass(frozen=True)
class CatalogModel:
    key: str                         # Unique stable identifier, e.g. "qwen4/Ultra"
    family_id: str                   # UI grouping key: "qwen4", "inkling", "hy4", "flash-next", "ling32", "qwen36", "ornith"
    family_title: str                # Human display family name
    variant: str                     # Build/quant name, e.g. "Ultra", "SQ-20", "SQ-64", "UD-IQ4_XS"
    provider: str                    # "Strata", "ISTA-DASLab", "Unsloth", "Gyro", "UkisAI", "NVIDIA", "Ornith AI"
    provider_rank: int               # Recommendation ordering: 1=Strata/ISTA-DASLab, 2=Unsloth, 3=Gyro, 4=others
    engine: str                      # Franken engine family: "q4-lite", "inkling", "hy4", "flash-next", "ling32", "q36"
    arch: str                        # Server arch identifier
    format: str                      # "strata" | "gguf" | "pack"
    download_gb: float               # Approximate download size in decimal GB
    weights_gib: float               # Active expert + trunk footprint in GiB (excluding SSD-only PLE/Engram)
    trunk_gib: float                 # Dense trunk + KV floor that must fit on the primary GPU (GiB)
    min_ram_gib: float               # Host RAM floor when experts spill outside VRAM (GiB)
    ssd_streaming: bool              # Can cold experts/tables stream from SSD if VRAM+RAM < weights_gib
    default_context: int
    primary_backends: tuple[str, ...]        # Allowed primary GPU vendors ("cuda", "hip", "sycl", "metal")
    pool_worker_backends: tuple[str, ...]    # Allowed Franken agent worker vendors ("cuda", "hip", "sycl", "cpu")
    file_patterns: tuple[str, ...]           # Glob / substring patterns for auto-discovering local files
    install_family: str                      # `strata launch --family <val>` selector
    install_model: str                       # `strata launch --model <val>` selector
    about: str
    engram_required: bool = False
    ple_required: bool = False
    supports_pooling: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["contexts"] = list(FAMILY_CONTEXTS.get(self.family_id, (8192, 32768, 65536, 131072)))
        return d


def build_full_catalog() -> list[CatalogModel]:
    """Returns the complete catalog of Strata-supported models & quant builds."""
    all_gpu = ("cuda", "hip", "sycl", "metal")
    all_workers = ("cuda", "hip", "sycl", "cpu")
    cu_hip = ("cuda", "hip")

    items: list[CatalogModel] = [
        # ---- Qwen4-35B-A3B (.strata + GGUF, q4-lite / main route) ----
        CatalogModel(
            key="qwen4/Ultra", family_id="qwen4", family_title="Qwen4-35B-A3B",
            variant="Ultra (.strata)", provider="Strata", provider_rank=1,
            engine="q4-lite", arch="qwen4exp_q4_lite", format="strata",
            download_gb=49.8, weights_gib=26.2, trunk_gib=5.5, min_ram_gib=8.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen4-35B-A3B-Ultra.strata",),
            install_family="qwen4", install_model="Ultra", ple_required=True,
            about="Highest-quality Qwen4 .strata build (28.1 GB + SSD PLE table). Fits 32 GB VRAM or pooled GPUs.",
        ),
        CatalogModel(
            key="qwen4/Balanced", family_id="qwen4", family_title="Qwen4-35B-A3B",
            variant="Balanced (.strata)", provider="Strata", provider_rank=1,
            engine="q4-lite", arch="qwen4exp_q4_lite", format="strata",
            download_gb=36.4, weights_gib=23.2, trunk_gib=5.0, min_ram_gib=8.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen4-35B-A3B-Balanced.strata",),
            install_family="qwen4", install_model="Balanced", ple_required=True,
            about="Balanced Qwen4 .strata build (24.9 GB + SSD PLE). Designed for 24 GB cards or mixed pools.",
        ),
        CatalogModel(
            key="qwen4/Compact", family_id="qwen4", family_title="Qwen4-35B-A3B",
            variant="Compact (.strata)", provider="Strata", provider_rank=1,
            engine="q4-lite", arch="qwen4exp_q4_lite", format="strata",
            download_gb=26.8, weights_gib=14.2, trunk_gib=4.0, min_ram_gib=6.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen4-35B-A3B-Compact.strata",),
            install_family="qwen4", install_model="Compact", ple_required=True,
            about="Compact Qwen4 .strata build (15.3 GB + SSD PLE). Fits 12-16 GB cards.",
        ),
        CatalogModel(
            key="qwen4/UD-Q4_K_XL", family_id="qwen4", family_title="Qwen4-35B-A3B",
            variant="UD-Q4_K_XL (GGUF)", provider="Unsloth", provider_rank=2,
            engine="q4-lite", arch="qwen4exp_q4_lite", format="gguf",
            download_gb=36.2, weights_gib=23.0, trunk_gib=5.5, min_ram_gib=10.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen4-35B-A3B-UD-Q4_K_XL",),
            install_family="qwen4", install_model="UD-Q4_K_XL",
            about="Unsloth Dynamic 4-bit GGUF of Qwen4-35B-A3B (24.7 GB trunk + 11.5 GB PLE shard).",
        ),
        CatalogModel(
            key="qwen4/GSQ-RCO-IQ3_S", family_id="qwen4", family_title="Qwen4-35B-A3B",
            variant="GSQ-RCO-IQ3_S (GGUF)", provider="ISTA-DASLab", provider_rank=1,
            engine="q4-lite", arch="qwen4exp_q4_lite", format="gguf",
            download_gb=31.0, weights_gib=19.5, trunk_gib=5.0, min_ram_gib=8.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen4-35B-A3B-GSQ-RCO-IQ3_S",),
            install_family="qwen4", install_model="GSQ-RCO-IQ3_S",
            about="ISTA-DASLab 3.5-bit GSQ-RCO GGUF of Qwen4-35B-A3B.",
        ),

        # ---- Inkling-2-Mini (.strata + GGUF, inkling) ----
        CatalogModel(
            key="inkling/SQ-20", family_id="inkling", family_title="Inkling-2-Mini",
            variant="SQ-20 (.strata)", provider="Strata", provider_rank=1,
            engine="inkling", arch="inkling2_loop", format="strata",
            download_gb=19.4, weights_gib=18.0, trunk_gib=3.8, min_ram_gib=4.0,
            ssd_streaming=False, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=("hip", "sycl", "cpu"),
            file_patterns=("Inkling-2-Mini-SQv2-20.strata", "Inkling-2-Mini-SQ-20.strata"),
            install_family="inkling", install_model="SQ-20",
            about="Full-quality Inkling-2-Mini .strata build (19.4 GB). Runs entirely in 24 GB VRAM.",
        ),
        CatalogModel(
            key="inkling/SQ-15", family_id="inkling", family_title="Inkling-2-Mini",
            variant="SQ-15 (.strata)", provider="Strata", provider_rank=1,
            engine="inkling", arch="inkling2_loop", format="strata",
            download_gb=14.4, weights_gib=13.4, trunk_gib=2.5, min_ram_gib=4.0,
            ssd_streaming=False, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=("hip", "sycl", "cpu"),
            file_patterns=("Inkling-2-Mini-SQ-15.strata",),
            install_family="inkling", install_model="SQ-15",
            about="Mid-size Inkling-2-Mini .strata build (14.4 GB). Fits 16 GB cards.",
        ),
        CatalogModel(
            key="inkling/SQ-10", family_id="inkling", family_title="Inkling-2-Mini",
            variant="SQ-10 (.strata)", provider="Strata", provider_rank=1,
            engine="inkling", arch="inkling2_loop", format="strata",
            download_gb=10.5, weights_gib=9.8, trunk_gib=2.2, min_ram_gib=4.0,
            ssd_streaming=False, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=("hip", "sycl", "cpu"),
            file_patterns=("Inkling-2-Mini-SQ-10.strata",),
            install_family="inkling", install_model="SQ-10",
            about="Compact Inkling-2-Mini .strata build (10.5 GB). Fits 12 GB cards and iGPUs.",
        ),
        CatalogModel(
            key="inkling/GSQ-RCO-IQ3_S", family_id="inkling", family_title="Inkling-2-Mini",
            variant="GSQ-RCO-IQ3_S (GGUF)", provider="ISTA-DASLab", provider_rank=1,
            engine="inkling", arch="inkling2_loop", format="gguf",
            download_gb=11.4, weights_gib=10.6, trunk_gib=2.5, min_ram_gib=4.0,
            ssd_streaming=False, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=("hip", "sycl", "cpu"),
            file_patterns=("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",),
            install_family="inkling", install_model="GSQ-RCO-IQ3_S",
            about="ISTA-DASLab 3.5-bit GGUF build of Inkling-2-Mini (11.4 GB).",
        ),
        CatalogModel(
            key="inkling/UD-Q4_K_XL", family_id="inkling", family_title="Inkling-2-Mini",
            variant="UD-Q4_K_XL (GGUF)", provider="Unsloth", provider_rank=2,
            engine="inkling", arch="inkling2_loop", format="gguf",
            download_gb=17.6, weights_gib=16.4, trunk_gib=2.5, min_ram_gib=4.0,
            ssd_streaming=False, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=("hip", "sycl", "cpu"),
            file_patterns=("Inkling-2-Mini-UD-Q4_K_XL.gguf",),
            install_family="inkling", install_model="UD-Q4_K_XL",
            about="Unsloth Dynamic 4-bit GGUF build of Inkling-2-Mini (17.6 GB).",
        ),

        # ---- Tencent Hy4-Flash (.strata + GGUF, hy4) ----
        CatalogModel(
            key="hy4/SQ-64", family_id="hy4", family_title="Tencent Hy4-Flash",
            variant="SQ-64 (.strata)", provider="Strata", provider_rank=1,
            engine="hy4", arch="hy4flash", format="strata",
            download_gb=129.6, weights_gib=57.6, trunk_gib=6.0, min_ram_gib=8.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Hy4-Flash-SQ-64.strata",),
            install_family="hy4", install_model="SQ-64", engram_required=True,
            about="Hy4-Flash SQ-64 (62 GB experts + 67.6 GB SSD Engram). Pools across HIP/CUDA primary + SYCL/HIP/CUDA/CPU workers.",
        ),
        CatalogModel(
            key="hy4/SQ-96", family_id="hy4", family_title="Tencent Hy4-Flash",
            variant="SQ-96 (.strata)", provider="Strata", provider_rank=1,
            engine="hy4", arch="hy4flash", format="strata",
            download_gb=157.2, weights_gib=83.3, trunk_gib=6.8, min_ram_gib=12.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Hy4-Flash-SQ-96.strata",),
            install_family="hy4", install_model="SQ-96", engram_required=True,
            about="Hy4-Flash SQ-96 (89.6 GB experts + SSD Engram). Ideal for large multi-GPU pools or 96+ GB RAM.",
        ),
        CatalogModel(
            key="hy4/SQ-128", family_id="hy4", family_title="Tencent Hy4-Flash",
            variant="SQ-128 (.strata)", provider="Strata", provider_rank=1,
            engine="hy4", arch="hy4flash", format="strata",
            download_gb=181.2, weights_gib=105.3, trunk_gib=7.6, min_ram_gib=16.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Hy4-Flash-SQ-128.strata",),
            install_family="hy4", install_model="SQ-128", engram_required=True,
            about="Hy4-Flash SQ-128 (113.7 GB experts + SSD Engram). Highest-precision Hy4 .strata tier.",
        ),
        CatalogModel(
            key="hy4/GGUF-Q4_K_M", family_id="hy4", family_title="Tencent Hy4-Flash",
            variant="Q4_K_M_MTP_Q8_0 (GGUF)", provider="AngelSlim", provider_rank=4,
            engine="hy4", arch="hy4-flash", format="gguf",
            download_gb=164.8, weights_gib=94.5, trunk_gib=8.0, min_ram_gib=64.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=("cuda",), pool_worker_backends=("cuda", "cpu"),
            file_patterns=("Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf",),
            install_family="hy4", install_model="Q4_K_M_MTP_Q8_0",
            about="AngelSlim Hy4-Flash full GGUF (NVIDIA CUDA only; prefers 16+ GB VRAM & 128 GB RAM).",
        ),
        CatalogModel(
            key="hy4/GGUF-Prune25", family_id="hy4", family_title="Tencent Hy4-Flash",
            variant="Q4_K_M_MTP_Q8_0_Prune25 (GGUF)", provider="AngelSlim", provider_rank=4,
            engine="hy4", arch="hy4-flash", format="gguf",
            download_gb=141.4, weights_gib=72.7, trunk_gib=8.0, min_ram_gib=48.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=("cuda",), pool_worker_backends=("cuda", "cpu"),
            file_patterns=("Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00001-of-00002.gguf",),
            install_family="hy4", install_model="Q4_K_M_MTP_Q8_0_Prune25",
            about="AngelSlim Hy4-Flash 25%-pruned GGUF (NVIDIA CUDA only; needs ~96 GB RAM).",
        ),

        # ---- Qwen3.8-Flash-Next (ISTA-DASLab -> Unsloth -> Gyro -> Swift -> NVFP4) ----
        CatalogModel(
            key="qwen/Q2_0", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="Q2_0 (ISTA-DASLab)", provider="ISTA-DASLab", provider_rank=1,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=66.4, weights_gib=34.0, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001",),
            install_family="qwen", install_model="Q2_0",
            about="ISTA-DASLab 2-bit GSQ-RCO (default recommendation, fastest Flash-Next quant).",
        ),
        CatalogModel(
            key="qwen/IQ2_XS", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="IQ2_XS (ISTA-DASLab)", provider="ISTA-DASLab", provider_rank=1,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=68.0, weights_gib=35.5, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001",),
            install_family="qwen", install_model="IQ2_XS",
            about="ISTA-DASLab 2-bit i-quant: higher quality than Q2_0 at similar speed.",
        ),
        CatalogModel(
            key="qwen/IQ3_XXS", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="IQ3_XXS (ISTA-DASLab)", provider="ISTA-DASLab", provider_rank=1,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=75.8, weights_gib=42.9, trunk_gib=4.5, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001",),
            install_family="qwen", install_model="IQ3_XXS",
            about="ISTA-DASLab 3-bit i-quant: strong quality across multi-GPU pools.",
        ),
        CatalogModel(
            key="qwen/IQ3_S", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="IQ3_S (ISTA-DASLab)", provider="ISTA-DASLab", provider_rank=1,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=83.6, weights_gib=50.3, trunk_gib=4.5, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001",),
            install_family="qwen", install_model="IQ3_S",
            about="ISTA-DASLab 3.5-bit i-quant: matches BF16 benchmarks; excels when pooled across 2+ GPUs.",
        ),
        CatalogModel(
            key="coder/IQ1_M", family_id="flash-next", family_title="Qwen3.8-Flash-Next Coder",
            variant="IQ1_M (ISTA-DASLab Coder)", provider="ISTA-DASLab", provider_rank=1,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=58.4, weights_gib=23.4, trunk_gib=4.2, min_ram_gib=8.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001",),
            install_family="coder", install_model="IQ1_M",
            about="Expert-pruned coding model (23.4 GiB arena). Fits 32 GB single GPU or fast 2-GPU pool.",
        ),
        CatalogModel(
            key="unsloth/UD-IQ1_M", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-IQ1_M (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=68.0, weights_gib=34.8, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-IQ1_M-00001",),
            install_family="unsloth", install_model="UD-IQ1_M",
            about="Smallest Unsloth Dynamic v3.1 Flash-Next quant (34.8 GiB experts).",
        ),
        CatalogModel(
            key="unsloth/UD-Q2_0", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q2_0 (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=70.5, weights_gib=37.4, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q2_0-00001",),
            install_family="unsloth", install_model="UD-Q2_0",
            about="Unsloth Dynamic v3.1 2-bit Flash-Next quant.",
        ),
        CatalogModel(
            key="unsloth/UD-IQ2_XS", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-IQ2_XS (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=75.8, weights_gib=42.3, trunk_gib=4.5, min_ram_gib=14.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-IQ2_XS-00001",),
            install_family="unsloth", install_model="UD-IQ2_XS",
            about="Unsloth Dynamic v3.1 2-bit i-quant.",
        ),
        CatalogModel(
            key="unsloth/UD-Q2_K_XL", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q2_K_XL (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=79.6, weights_gib=46.0, trunk_gib=4.5, min_ram_gib=14.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q2_K_XL-00001",),
            install_family="unsloth", install_model="UD-Q2_K_XL",
            about="Unsloth Dynamic v3.1 2/3-bit mixed K-quant.",
        ),
        CatalogModel(
            key="unsloth/UD-IQ3_XXS", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-IQ3_XXS (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=83.6, weights_gib=50.3, trunk_gib=4.5, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-IQ3_XXS-00001",),
            install_family="unsloth", install_model="UD-IQ3_XXS",
            about="Unsloth Dynamic v3.1 3-bit i-quant.",
        ),
        CatalogModel(
            key="unsloth/UD-Q3_K_XL", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q3_K_XL (Unsloth v3.1)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=89.5, weights_gib=56.2, trunk_gib=4.5, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q3_K_XL-00001",),
            install_family="unsloth", install_model="UD-Q3_K_XL",
            about="Unsloth Dynamic v3.1 3/4-bit mixed K-quant.",
        ),
        CatalogModel(
            key="unsloth/UD-IQ4_XS", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-IQ4_XS (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=93.7, weights_gib=55.5, trunk_gib=4.8, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-IQ4_XS-00001",),
            install_family="unsloth", install_model="UD-IQ4_XS",
            about="Unsloth Dynamic ~4-bit i-quant (55.5 GiB experts). Benchmarked at 52.6 tok/s on 7900 XTX + B70 pool.",
        ),
        CatalogModel(
            key="unsloth/UD-Q4_K_XL", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q4_K_XL (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=111.3, weights_gib=71.7, trunk_gib=5.0, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001",),
            install_family="unsloth", install_model="UD-Q4_K_XL",
            about="Unsloth Dynamic 4-bit K-quant (71.7 GiB experts).",
        ),
        CatalogModel(
            key="unsloth/UD-Q5_K_XL", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q5_K_XL (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=158.3, weights_gib=91.6, trunk_gib=5.5, min_ram_gib=24.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q5_K_XL-00001",),
            install_family="unsloth", install_model="UD-Q5_K_XL",
            about="Unsloth Dynamic 5-bit K-quant (near-Q8 quality).",
        ),
        CatalogModel(
            key="unsloth/UD-Q6_K_XL", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="UD-Q6_K_XL (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=169.2, weights_gib=101.7, trunk_gib=5.5, min_ram_gib=24.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-UD-Q6_K_XL-00001",),
            install_family="unsloth", install_model="UD-Q6_K_XL",
            about="Unsloth Dynamic 6-bit K-quant.",
        ),
        CatalogModel(
            key="unsloth/Q8_0", family_id="flash-next", family_title="Qwen3.8-Flash-Next",
            variant="Q8_0 (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=188.2, weights_gib=119.5, trunk_gib=6.0, min_ram_gib=32.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-Q8_0-00001",),
            install_family="unsloth", install_model="Q8_0",
            about="Full 8-bit reference quantization (for large multi-GPU / 192 GB RAM rigs).",
        ),
        CatalogModel(
            key="gyro/Gyro-S", family_id="flash-next", family_title="Qwen3.8-Flash-Next (Gyro)",
            variant="Gyro-S (memory-saving)", provider="Gyro", provider_rank=3,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=58.5, weights_gib=25.8, trunk_gib=3.5, min_ram_gib=8.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-Gyro-S",),
            install_family="gyro", install_model="Gyro-S",
            about="Memory-saving fallback (~27.6 GB VRAM+RAM total); currently slower than ISTA-DASLab Q2_0.",
        ),
        CatalogModel(
            key="gyro/Gyro-M", family_id="flash-next", family_title="Qwen3.8-Flash-Next (Gyro)",
            variant="Gyro-M (memory-saving)", provider="Gyro", provider_rank=3,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=92.0, weights_gib=32.1, trunk_gib=4.0, min_ram_gib=10.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.8-Flash-Next-Gyro-M",),
            install_family="gyro", install_model="Gyro-M",
            about="Memory-saving ~IQ3_XXS quality (~35 GB VRAM+RAM total); currently slower than Q2_0.",
        ),
        CatalogModel(
            key="swift/IQ2_XS", family_id="flash-next", family_title="Swift 1.5 (Flash-Next)",
            variant="IQ2_XS (UkisAI)", provider="UkisAI", provider_rank=4,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=68.0, weights_gib=35.5, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001",),
            install_family="swift", install_model="IQ2_XS",
            about="Swift 1.5 fine-tune of Flash-Next (shorter thinking chains).",
        ),
        CatalogModel(
            key="swift/IQ3_XXS", family_id="flash-next", family_title="Swift 1.5 (Flash-Next)",
            variant="IQ3_XXS (UkisAI)", provider="UkisAI", provider_rank=4,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=75.8, weights_gib=42.9, trunk_gib=4.5, min_ram_gib=14.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001",),
            install_family="swift", install_model="IQ3_XXS",
            about="Swift 1.5 3-bit i-quant.",
        ),
        CatalogModel(
            key="swift/IQ3_S", family_id="flash-next", family_title="Swift 1.5 (Flash-Next)",
            variant="IQ3_S (UkisAI)", provider="UkisAI", provider_rank=4,
            engine="flash-next", arch="flash_next", format="gguf",
            download_gb=83.6, weights_gib=50.3, trunk_gib=4.5, min_ram_gib=16.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001",),
            install_family="swift", install_model="IQ3_S",
            about="Swift 1.5 3.5-bit i-quant.",
        ),
        CatalogModel(
            key="nvfp4/NVFP4", family_id="flash-next", family_title="Qwen3.8-Flash-Next (NVFP4)",
            variant="NVFP4 (NVIDIA only)", provider="NVIDIA", provider_rank=4,
            engine="flash-next", arch="flash_next", format="pack",
            download_gb=128.0, weights_gib=63.3, trunk_gib=5.0, min_ram_gib=24.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=("cuda",), pool_worker_backends=("cuda", "cpu"),
            file_patterns=("strata-nvfp4", "NVFP4"),
            install_family="nvfp4", install_model="NVFP4",
            about="4-bit NVFP4 GPTQ pack (NVIDIA CUDA only; FP4 tensor cores on RTX 50).",
        ),
        CatalogModel(
            key="nvfp4/NVFP4-QAD", family_id="flash-next", family_title="Qwen3.8-Flash-Next (NVFP4)",
            variant="NVFP4-QAD (NVIDIA only)", provider="NVIDIA", provider_rank=4,
            engine="flash-next", arch="flash_next", format="pack",
            download_gb=102.2, weights_gib=63.3, trunk_gib=5.0, min_ram_gib=24.0,
            ssd_streaming=True, default_context=32768,
            primary_backends=("cuda",), pool_worker_backends=("cuda", "cpu"),
            file_patterns=("NVFP4-QAD", "FP4-Local"),
            install_family="nvfp4", install_model="NVFP4-QAD",
            about="NVIDIA FP4-Local QAD checkpoint (NVIDIA CUDA only).",
        ),

        # ---- Ling-3.2-Air (104B MoE, .strata, ling32) ----
        CatalogModel(
            key="ling32/SQ-96", family_id="ling32", family_title="Ling-3.2-Air (104B)",
            variant="SQ-96 (.strata)", provider="Strata", provider_rank=1,
            engine="ling32", arch="ling32", format="strata",
            download_gb=86.8, weights_gib=80.9, trunk_gib=5.5, min_ram_gib=12.0,
            ssd_streaming=True, default_context=131072,
            primary_backends=all_gpu, pool_worker_backends=all_workers,
            file_patterns=("Ling-3.2-Air-SQ-96.strata",),
            install_family="ling32", install_model="SQ-96",
            about="104B MoE (40x512 experts, 86.8 GB). 3-tier VRAM / RAM / NVMe + multi-GPU pooling.",
        ),

        # ---- Qwen3.6-35B-A3B (qwen35moe GGUF, q36) ----
        CatalogModel(
            key="qwen36/UD-Q4_K_XL", family_id="qwen36", family_title="Qwen3.6-35B-A3B",
            variant="UD-Q4_K_XL (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=22.9, weights_gib=21.3, trunk_gib=3.5, min_ram_gib=8.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",),
            install_family="qwen36", install_model="UD-Q4_K_XL",
            about="Qwen3.6 35B MoE 4-bit GGUF (22.9 GB). CUDA/HIP primary + optional SYCL/CPU pool.",
        ),
        CatalogModel(
            key="qwen36/UD-Q6_K_XL", family_id="qwen36", family_title="Qwen3.6-35B-A3B",
            variant="UD-Q6_K_XL (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=32.6, weights_gib=30.4, trunk_gib=4.0, min_ram_gib=10.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",),
            install_family="qwen36", install_model="UD-Q6_K_XL",
            about="Qwen3.6 35B MoE 6-bit GGUF (32.6 GB). Great fit for 2-GPU pools.",
        ),
        CatalogModel(
            key="qwen36/Q8_0", family_id="qwen36", family_title="Qwen3.6-35B-A3B",
            variant="Q8_0 (Unsloth)", provider="Unsloth", provider_rank=2,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=37.8, weights_gib=35.2, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Qwen3.6-35B-A3B-Q8_0.gguf",),
            install_family="qwen36", install_model="Q8_0",
            about="Qwen3.6 35B MoE 8-bit GGUF (37.8 GB). Pools cleanly across 2+ cards.",
        ),

        # ---- Ornith-1.5-35B-A3B (qwen35moe GGUF, q36) ----
        CatalogModel(
            key="ornith/Q4_K_M", family_id="ornith", family_title="Ornith-1.5-35B-A3B",
            variant="Q4_K_M", provider="Ornith AI", provider_rank=4,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=21.7, weights_gib=20.2, trunk_gib=3.5, min_ram_gib=8.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Ornith-1.5-35B-Q4_K_M.gguf",),
            install_family="ornith", install_model="Q4_K_M",
            about="Ornith-1.5 35B MoE 4-bit GGUF (21.7 GB; shares qwen35moe engine).",
        ),
        CatalogModel(
            key="ornith/Q5_K_M", family_id="ornith", family_title="Ornith-1.5-35B-A3B",
            variant="Q5_K_M", provider="Ornith AI", provider_rank=4,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=25.3, weights_gib=23.6, trunk_gib=3.8, min_ram_gib=8.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Ornith-1.5-35B-Q5_K_M.gguf",),
            install_family="ornith", install_model="Q5_K_M",
            about="Ornith-1.5 35B MoE 5-bit GGUF (25.3 GB).",
        ),
        CatalogModel(
            key="ornith/Q6_K", family_id="ornith", family_title="Ornith-1.5-35B-A3B",
            variant="Q6_K", provider="Ornith AI", provider_rank=4,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=29.2, weights_gib=27.2, trunk_gib=4.0, min_ram_gib=10.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Ornith-1.5-35B-Q6_K.gguf",),
            install_family="ornith", install_model="Q6_K",
            about="Ornith-1.5 35B MoE 6-bit GGUF (29.2 GB).",
        ),
        CatalogModel(
            key="ornith/Q8_0", family_id="ornith", family_title="Ornith-1.5-35B-A3B",
            variant="Q8_0", provider="Ornith AI", provider_rank=4,
            engine="q36", arch="qwen35moe", format="gguf",
            download_gb=37.8, weights_gib=35.2, trunk_gib=4.5, min_ram_gib=12.0,
            ssd_streaming=False, default_context=131072,
            primary_backends=cu_hip, pool_worker_backends=all_workers,
            file_patterns=("Ornith-1.5-35B-Q8_0.gguf",),
            install_family="ornith", install_model="Q8_0",
            about="Ornith-1.5 35B MoE 8-bit GGUF (37.8 GB).",
        ),
    ]
    return items


CATALOG: list[CatalogModel] = build_full_catalog()
CATALOG_BY_KEY: dict[str, CatalogModel] = {m.key: m for m in CATALOG}


# ---------------------------------------------------------------------------
# Hardware-combo fit evaluation for arbitrary 1..N GPU (+ CPU) pools
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    fits: bool
    tier: str                      # "All-VRAM" | "Pooled VRAM" | "VRAM + RAM" | "VRAM + RAM + SSD" | "Won't fit" | "Unsupported"
    primary_gpu_id: str | None     # Recommended primary device id ("hip:0", etc.)
    worker_gpu_ids: list[str]      # Secondary GPU ids in the pool
    pool_vram_gib: float
    est_vram_used_gib: float
    est_ram_used_gib: float
    vram_coverage_pct: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pick_primary_for_model(
    model: CatalogModel,
    pool_gpus: Sequence[dict[str, Any]],
    preferred_primary: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Selects a valid primary GPU for `model` from `pool_gpus` and returns (primary, workers)."""
    if not pool_gpus:
        return None, []
    eligible = [g for g in pool_gpus if str(g.get("vendor", "")).lower() in model.primary_backends]
    # The standalone Intel runner does not speak the Franken worker protocol.
    if model.engine == "hy4" and len(pool_gpus) > 1:
        eligible = [g for g in eligible if g["vendor"].lower() in ("hip", "cuda")]
    if not eligible:
        return None, list(pool_gpus)
    if preferred_primary:
        for g in eligible:
            if g.get("id") == preferred_primary:
                workers = [x for x in pool_gpus if x.get("id") != g.get("id")]
                return g, workers
    # Prefer CUDA > HIP > SYCL > Metal among eligible primaries, breaking ties by VRAM descending.
    vendor_pref = {"cuda": 0, "hip": 1, "sycl": 2, "metal": 3}
    eligible_sorted = sorted(
        eligible,
        key=lambda g: (vendor_pref.get(str(g.get("vendor", "")).lower(), 9), -float(g.get("vram_gib", 0.0))),
    )
    primary = eligible_sorted[0]
    workers = [x for x in pool_gpus if x.get("id") != primary.get("id")]
    return primary, workers


def evaluate_model_fit(
    model: CatalogModel,
    pool_gpus: Sequence[dict[str, Any]],
    *,
    include_cpu: bool = False,
    ram_budget_gib: float = 32.0,
    preferred_primary: str | None = None,
    unified_memory: bool = False,
) -> FitResult:
    """Evaluates whether `model` fits on a given pool of 1..N GPUs (+ optional CPU tier)."""
    if not pool_gpus:
        return FitResult(
            fits=False, tier="Unsupported", primary_gpu_id=None, worker_gpu_ids=[],
            pool_vram_gib=0.0, est_vram_used_gib=0.0, est_ram_used_gib=0.0,
            vram_coverage_pct=0, reason="Assign at least one GPU to this pool.",
        )

    primary, workers = pick_primary_for_model(model, pool_gpus, preferred_primary)
    if primary is None or (model.engine == "hy4" and primary["vendor"].lower() == "sycl" and include_cpu):
        vendors = sorted({str(g.get("vendor", "")).upper() for g in pool_gpus})
        allowed = "/".join(v.upper() for v in model.primary_backends)
        reason = f"Requires {allowed} primary GPU (pool has {'/'.join(vendors)})."
        if model.engine == "hy4" and model.format == "strata" and "SYCL" in vendors:
            reason = "Use one Intel GPU without a CPU worker, or choose an AMD or NVIDIA primary for pooling."
        return FitResult(
            fits=False, tier="Unsupported", primary_gpu_id=None, worker_gpu_ids=[],
            pool_vram_gib=round(sum(float(g.get("vram_gib", 0.0)) for g in pool_gpus), 1),
            est_vram_used_gib=0.0, est_ram_used_gib=0.0, vram_coverage_pct=0,
            reason=reason,
        )

    # Check worker compatibility if pool has > 1 GPU.
    incompatible_workers = [
        w for w in workers
        if str(w.get("vendor", "")).lower() not in model.pool_worker_backends
    ]
    if incompatible_workers and not model.supports_pooling:
        return FitResult(
            fits=False, tier="Unsupported", primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(sum(float(g.get("vram_gib", 0.0)) for g in pool_gpus), 1),
            est_vram_used_gib=0.0, est_ram_used_gib=0.0, vram_coverage_pct=0,
            reason="This build does not support multi-GPU pooling.",
        )

    # Usable VRAM per card: reserve ~1.5 GiB on primary for WDDM/KV/activations and ~1.0 GiB per worker.
    primary_vram = float(primary.get("vram_gib", 0.0))
    usable_primary = max(0.0, primary_vram - 1.5)
    usable_workers = [
        max(0.0, float(w.get("vram_gib", 0.0)) - 1.0)
        for w in workers
        if w not in incompatible_workers
    ]
    total_raw_vram = primary_vram + sum(float(w.get("vram_gib", 0.0)) for w in workers)
    usable_vram = usable_primary + sum(usable_workers)

    # Primary GPU must hold at least the dense trunk + small KV floor.
    if primary_vram < model.trunk_gib and not unified_memory:
        return FitResult(
            fits=False, tier="Won't fit", primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(total_raw_vram, 1),
            est_vram_used_gib=0.0, est_ram_used_gib=0.0, vram_coverage_pct=0,
            reason=f"Primary GPU ({primary_vram:.1f} GiB) is below trunk floor ({model.trunk_gib:.1f} GiB).",
        )

    need_gib = model.weights_gib
    if unified_memory:
        # Apple Silicon unified memory: count total pool once (min of usable_vram and ram_budget_gib).
        avail_unified = max(usable_vram, ram_budget_gib)
        if avail_unified >= need_gib:
            return FitResult(
                fits=True, tier="All-VRAM", primary_gpu_id=primary.get("id"),
                worker_gpu_ids=[w.get("id", "") for w in workers],
                pool_vram_gib=round(total_raw_vram, 1),
                est_vram_used_gib=round(need_gib, 1), est_ram_used_gib=round(need_gib, 1),
                vram_coverage_pct=100,
                reason=f"Fits in unified memory ({need_gib:.1f} / {avail_unified:.1f} GiB).",
            )
        if model.ssd_streaming and avail_unified >= model.trunk_gib + 4.0:
            cov = int(min(99, max(10, round(100.0 * avail_unified / need_gib))))
            return FitResult(
                fits=True, tier="VRAM + RAM + SSD", primary_gpu_id=primary.get("id"),
                worker_gpu_ids=[w.get("id", "") for w in workers],
                pool_vram_gib=round(total_raw_vram, 1),
                est_vram_used_gib=round(avail_unified, 1), est_ram_used_gib=round(avail_unified, 1),
                vram_coverage_pct=cov,
                reason=f"Fits unified memory + SSD streaming (~{cov}% resident).",
            )
        return FitResult(
            fits=False, tier="Won't fit", primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(total_raw_vram, 1),
            est_vram_used_gib=0.0, est_ram_used_gib=0.0, vram_coverage_pct=0,
            reason=f"Needs {need_gib:.1f} GiB unified memory (budget {avail_unified:.1f} GiB).",
        )

    # Discrete multi-GPU + host RAM budget evaluation.
    vram_used = min(need_gib, usable_vram)
    spill_gib = max(0.0, need_gib - usable_vram)
    vram_cov = int(min(100, round(100.0 * vram_used / max(0.1, need_gib))))

    # Active host RAM footprint: runtime overhead (~2-4 GiB) + spilled experts (capped by ram_budget_gib if SSD streaming).
    runtime_overhead = 2.0 if spill_gib == 0.0 else 3.5
    if spill_gib <= 0.05:
        tier = "Pooled VRAM" if len(workers) > 0 else "All-VRAM"
        note = (
            f"100% resident across {len(pool_gpus)} pooled GPUs ({usable_vram:.1f} GiB usable VRAM)."
            if len(workers) > 0 else
            f"100% resident in {primary.get('name', primary.get('id'))} VRAM ({usable_vram:.1f} GiB usable)."
        )
        return FitResult(
            fits=True, tier=tier, primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(total_raw_vram, 1),
            est_vram_used_gib=round(vram_used, 1),
            est_ram_used_gib=round(runtime_overhead, 1),
            vram_coverage_pct=100,
            reason=note,
        )

    # Spill fits completely in the pool's allocated RAM share.
    ram_needed_all = spill_gib + runtime_overhead
    if ram_needed_all <= ram_budget_gib:
        cpu_tag = " + CPU worker" if include_cpu else ""
        return FitResult(
            fits=True, tier="VRAM + RAM", primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(total_raw_vram, 1),
            est_vram_used_gib=round(vram_used, 1),
            est_ram_used_gib=round(ram_needed_all, 1),
            vram_coverage_pct=vram_cov,
            reason=f"{vram_cov}% in VRAM ({vram_used:.1f} GiB) + {spill_gib:.1f} GiB in RAM{cpu_tag} (fits {ram_budget_gib:.1f} GiB RAM share).",
        )

    # Model supports SSD streaming for coldest experts (Hy4, Qwen4, Flash-Next, Ling-3.2).
    if model.ssd_streaming and ram_budget_gib >= max(6.0, model.min_ram_gib * 0.5):
        ram_cap = min(ram_needed_all, ram_budget_gib)
        ssd_gib = max(0.0, need_gib - vram_used - max(0.0, ram_cap - runtime_overhead))
        engram_note = " + SSD Engram" if model.engram_required else ""
        return FitResult(
            fits=True, tier="VRAM + RAM + SSD", primary_gpu_id=primary.get("id"),
            worker_gpu_ids=[w.get("id", "") for w in workers],
            pool_vram_gib=round(total_raw_vram, 1),
            est_vram_used_gib=round(vram_used, 1),
            est_ram_used_gib=round(ram_cap, 1),
            vram_coverage_pct=vram_cov,
            reason=f"{vram_cov}% in VRAM ({vram_used:.1f} GiB), {ram_cap:.1f} GiB RAM budget, ~{ssd_gib:.1f} GiB cold on SSD{engram_note}.",
        )

    return FitResult(
        fits=False, tier="Won't fit", primary_gpu_id=primary.get("id"),
        worker_gpu_ids=[w.get("id", "") for w in workers],
        pool_vram_gib=round(total_raw_vram, 1),
        est_vram_used_gib=round(vram_used, 1),
        est_ram_used_gib=round(ram_needed_all, 1),
        vram_coverage_pct=vram_cov,
        reason=f"Needs {ram_needed_all:.1f} GiB host RAM for spilled weights (pool RAM share is {ram_budget_gib:.1f} GiB).",
    )


# ---------------------------------------------------------------------------
# Cross-OS local model & engine auto-discovery (zero hardcoded user paths)
# ---------------------------------------------------------------------------

def default_config_dir(platform_override: str | None = None) -> Path:
    p = (platform_override or sys.platform).lower()
    if p.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "FrankenStrata"
    if p == "darwin" or p.startswith("mac"):
        return Path.home() / "Library" / "Application Support" / "FrankenStrata"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "frankenstrata"


def default_model_search_dirs(extra_dirs: Sequence[str | Path] = ()) -> list[Path]:
    """Builds a clean, cross-OS list of candidate model directories without machine-specific paths."""
    candidates: list[Path] = []
    for raw in extra_dirs:
        if raw:
            candidates.append(Path(raw).expanduser())
    for env_var in ("STRATA_MODELS_DIR", "STRATA_DATA_DIR", "FRANKEN_DATA_DIR"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val).expanduser()
            candidates.extend([p, p / "models"])

    # Standard Strata data directories per OS.
    if sys.platform.startswith("win"):
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        candidates.extend([local_app / "Strata" / "models", Path.home() / "Strata-data" / "models"])
        # Check common root `<Drive>:\Strata-data\models` on mounted local drives cleanly.
        for letter in "CDEFGH":
            root = Path(f"{letter}:\\Strata-data\\models")
            if root.is_dir():
                candidates.append(root)
    elif sys.platform == "darwin":
        candidates.extend([
            Path.home() / "Library" / "Application Support" / "Strata" / "models",
            Path.home() / "Strata-data" / "models",
        ])
    else:
        xdg = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        candidates.extend([
            xdg / "strata" / "models",
            Path.home() / "Strata-data" / "models",
        ])

    # Deduplicate preserving order, keep only existing dirs.
    seen: set[str] = set()
    out: list[Path] = []
    for c in candidates:
        try:
            res = str(c.resolve())
        except OSError:
            res = str(c)
        if res not in seen and c.is_dir():
            seen.add(res)
            out.append(c)
    return out


def discover_local_models(
    search_dirs: Sequence[str | Path],
    catalog: Sequence[CatalogModel] = CATALOG,
) -> dict[str, dict[str, Any]]:
    """Scans `search_dirs` (up to depth 3) and matches downloaded files to catalog models."""
    found_files: list[Path] = []
    for root in search_dirs:
        rp = Path(root).expanduser()
        if not rp.is_dir():
            continue
        try:
            for item in rp.iterdir():
                if item.is_file():
                    found_files.append(item)
                elif item.is_dir():
                    try:
                        for sub in item.iterdir():
                            if sub.is_file():
                                found_files.append(sub)
                            elif sub.is_dir():
                                try:
                                    for leaf in sub.iterdir():
                                        if leaf.is_file():
                                            found_files.append(leaf)
                                except OSError:
                                    pass
                    except OSError:
                        pass
        except OSError:
            continue

    results: dict[str, dict[str, Any]] = {}
    for m in catalog:
        match_path: Path | None = None
        for fp in found_files:
            name = fp.name
            if name.endswith(".done") or name.endswith(".bad") or name.endswith(".part"):
                continue
            if any(pat.lower() in name.lower() for pat in m.file_patterns):
                match_path = fp
                break
        if match_path is None:
            continue
        parent = match_path.parent
        sidecars: dict[str, str] = {}
        # Detect common sidecar files (Engram, PLE, Vision, Tokenizer).
        try:
            for sib in parent.iterdir():
                n = sib.name.lower()
                if n.endswith(".done"):
                    continue
                if "engram" in n and n.endswith(".strata"):
                    sidecars["engram"] = str(sib)
                elif "ple" in n and n.endswith(".gguf"):
                    # Prefer Q8_0 if present, else Q4.
                    if "ple" not in sidecars or "q8" in n:
                        sidecars["ple"] = str(sib)
                elif "vision" in n and n.endswith(".strata"):
                    sidecars["vision"] = str(sib)
                elif sib.is_dir() and n == "tokenizer":
                    sidecars["tokenizer_dir"] = str(sib)
                elif n == "vocab.json":
                    sidecars["exported_tokenizer"] = str(parent)
        except OSError:
            pass
        try:
            size_gb = round(match_path.stat().st_size / 1e9, 2)
        except OSError:
            size_gb = m.download_gb
        if m.engine == "flash-next" and parent.parent.name.lower() == "models":
            # Strata stores prepared packs beside models, under the same tag.
            pack = parent.parent.with_name("packs") / parent.name.lower()
            required = ("dense.bin", "index.txt", "native_experts.txt", "tokenizer/vocab.json")
            if all((pack / f).is_file() for f in required):
                sidecars["pack"] = str(pack)
        results[m.key] = {
            "downloaded": True,
            "path": str(match_path),
            "dir": str(parent),
            "size_gb": size_gb,
            "sidecars": sidecars,
        }
    return results


@lru_cache(maxsize=64)
def _agent_flags(path: Path, size: int, mtime_ns: int) -> tuple[bool, bool]:
    """Check the option names without executing a discovered binary or probing a GPU."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        mixed = data.find(b"--franken-agent") >= 0 and data.find(b"--franken-cost-model") >= 0
        return mixed, mixed and data.find(b"--franken-hot-stride") >= 0


def discover_local_engines(
    engine_dirs: Sequence[str | Path] = (),
    repo_root: Path = REPO_ROOT,
) -> dict[str, dict[str, str]]:
    """Discovers installed Strata engine & Franken agent binaries across search folders.

    Returns `{engine_family: {vendor_or_role: absolute_binary_path}}`, e.g.:
      {"q4-lite": {"sycl": ".../strata.exe"}, "inkling": {"hip": ".../strata-inkling.exe"},
       "hy4": {"hip": ".../strata-hy4.exe", "agent-sycl": ".../franken-agent-hy4-sycl.exe", ...}}
    """
    ext = ".exe" if sys.platform.startswith("win") else ""
    dirs: list[Path] = []
    for raw in engine_dirs:
        if raw:
            p = Path(raw).expanduser()
            if p.is_dir():
                dirs.append(p)
                try:
                    for sub in sorted(p.iterdir()):
                        if sub.is_dir():
                            dirs.append(sub)
                except OSError:
                    pass
    # Also scan repo build dirs & standard Strata component locations.
    for sub in ("build-hip-franken", "build-sycl-franken", "build-cuda-franken", "build-hip-q4lite",
                "build-sycl-q4lite", "build-hy4-hip", "build-hy4-sycl", "build-hy4-sycl-bmg",
                "build-hy4-sycl-fat", "build-hy4-sycl-acm", "build"):
        cand = repo_root / sub
        if cand.is_dir():
            dirs.append(cand)
    if sys.platform.startswith("win"):
        comp = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "Strata" / "components"
    elif sys.platform == "darwin":
        comp = Path.home() / "Library" / "Application Support" / "Strata" / "components"
    else:
        comp = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "strata" / "components"
    if comp.is_dir():
        try:
            for sub in comp.rglob("*"):
                if sub.is_dir():
                    dirs.append(sub)
        except OSError:
            pass

    discovered: dict[str, dict[str, str]] = {}

    def _infer_vendor(path: Path) -> str:
        # Package metadata wins over unrelated words in the installation path.
        bj = path.parent / "BUILD.json"
        if bj.is_file():
            try:
                data = json.loads(bj.read_text(encoding="utf-8"))
                be = str(data.get("backend") or "").lower()
                if be in ("cuda", "hip", "sycl", "metal"):
                    return be
            except (OSError, ValueError):
                pass
        low = str(path).lower()
        if "sycl" in low or "intel" in low:
            return "sycl"
        if "cuda" in low or "nvidia" in low:
            return "cuda"
        if "metal" in low or "mac" in low:
            return "metal"
        if "hip" in low or "amd" in low or "rocm" in low:
            return "hip"
        try:
            sibs = [s.name.lower() for s in path.parent.iterdir() if s.is_file() and not s.name.lower().startswith("franken-agent-")]
            if any("cudart" in s for s in sibs) and not any("amdhip" in s for s in sibs):
                return "cuda"
            if any(s.startswith(("sycl", "libsycl")) for s in sibs) and not any("amdhip" in s or "cudart" in s for s in sibs):
                return "sycl"
        except OSError:
            pass
        return "metal" if sys.platform == "darwin" else "hip"

    def _record(family: str, role: str, path: Path) -> None:
        slot = discovered.setdefault(family, {})
        if role not in slot:
            slot[role] = str(path)

    primary_names = {
        f"strata{ext}": ("flash-next", "q4-lite"),
        f"strata-q4-lite{ext}": ("q4-lite",),
        f"strata-inkling{ext}": ("inkling",),
        f"strata-hy4{ext}": ("hy4",),
        f"strata-ling32{ext}": ("ling32",),
        f"strata-q36{ext}": ("q36",),
    }

    flash_candidates: list[tuple[str, Path]] = []
    for d in dirs:
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        for fp in entries:
            if not fp.is_file():
                continue
            name = fp.name
            if name == f"strata-hy4-sycl{ext}":
                _record("hy4", "sycl", fp)
            elif name == f"strata-franken{ext}":
                flash_candidates.append((_infer_vendor(fp), fp))
            elif name in primary_names:
                vendor = _infer_vendor(fp)
                fams = primary_names[name]
                # Distinguish qwen4-specific strata.exe from generic flash-next strata.exe when folder says qwen4/q4.
                if name == f"strata{ext}" and ("qwen4" in str(d).lower() or "q4" in str(d).lower()):
                    # A dedicated Qwen4 package takes precedence over the generic engine.
                    discovered.setdefault("q4-lite", {})[vendor] = str(fp)
                else:
                    if "flash-next" in fams:
                        flash_candidates.append((vendor, fp))
                    for fam in fams:
                        _record(fam, vendor, fp)
            elif name == f"franken-profile{ext}":
                _record("profiler", "bin", fp)
            elif name.startswith("franken-agent-"):
                stem = name[:-4] if ext and name.lower().endswith(".exe") else name
                parts = stem.split("-")  # e.g. franken-agent-hy4-sycl or franken-agent-sycl
                if len(parts) == 3:
                    vendor = parts[2]
                    _record("flash-next", f"agent-{vendor}", fp)
                    # Dedicated Flash-Next builds have no Qwen4 expert kernels.
                    if not d.name.lower().startswith("flash-next-"):
                        _record("q4-lite", f"agent-{vendor}", fp)
                elif len(parts) >= 4:
                    fam = parts[2]
                    vendor = parts[3]
                    _record(fam, f"agent-{vendor}", fp)
    # Keep packaged solo engines first, even when a separate worker-capable build exists.
    if any(k.startswith("agent-") for k in discovered.get("flash-next", {})):
        for vendor, path in flash_candidates:
            if f"mixed-{vendor}" in discovered["flash-next"]:
                continue
            try:
                stat = path.stat()
                if not stat.st_size:
                    continue
                mixed, split = _agent_flags(path, stat.st_size, stat.st_mtime_ns)
                if mixed:
                    _record("flash-next", f"mixed-{vendor}", path)
                if split:
                    _record("flash-next", f"hot-stride-{vendor}", path)
            except (OSError, ValueError):
                continue
    return discovered
