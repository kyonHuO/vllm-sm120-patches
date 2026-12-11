"""SM120 (RTX 5090) Skinny-GEMV engine patch for Qwen4-35B-A3B.

Registers cold-L2-verified SM120 CuTe-DSL SkinnyGemmConfig plans into vLLM's
native `qwen4_exp.nvidia.low_latency_gemm` custom-op pipeline (`M <= 16`).
For `M > 16` (24/32-conc and all chunked Prefill), falls straight through to
`torch.nn.functional.linear` (cuBLASLt) with zero workspace VRAM overhead.
"""

from __future__ import annotations

import os
from collections import Counter

_INSTALLED = False


def _build_sm120_plans(max_m: int):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig

    raw = {
        # LM head (248320 x 2048)
        (248320, 2048): {
            1: SkinnyGemmConfig(1, 32, 1, k_unroll=4, vector_width=2, static_k=2048),
            2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        },
        # GDN fused QKVZ projection (30 layers)
        (12288, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        },
        # PLE fused KV projection (1 layer)
        (10240, 2048): {
            1: SkinnyGemmConfig(1, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        },
        # QSA fused QKV/gate + indexer Q/K projection (10 layers)
        (9856, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=1, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        },
        # Fallback QKV without indexer merge
        (9216, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=1, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        },
        # GDN out_proj (30) + QSA o_proj (10)
        (2048, 4096): {
            1: SkinnyGemmConfig(1, 32, 4, k_unroll=2, vector_width=8, static_k=4096),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=8, static_k=4096),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=4096),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=8, static_k=4096),
            16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=8, static_k=4096),
        },
        # Shared-expert fused gate/up projection (40 layers)
        (1024, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=8, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
            16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=8, static_k=2048),
        },
        # Shared-expert down projection (40 layers)
        (2048, 512): {
            1: SkinnyGemmConfig(1, 64, 2, k_unroll=4, vector_width=4, static_k=512),
            2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=512),
            8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=512),
        },
        # MoE router gate (40 layers)
        (256, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
            16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=8, static_k=2048),
        },
        # GDN fused B/A projection (30 layers)
        (64, 2048): {
            1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
            16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=8, static_k=2048),
        },
        # Shared-expert gate scalar (40 layers)
        (1, 2048): {
            1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
            2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
            4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
            8: SkinnyGemmConfig(8, 256, 1, k_unroll=2, vector_width=4, static_k=2048),
        },
        # Final HC down projection (1 layer)
        (256, 8192): {
            1: SkinnyGemmConfig(1, 256, 1, k_unroll=2, vector_width=8, static_k=8192),
            2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=8192),
            4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=8192),
            8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=8192),
        },
    }

    filtered = {}
    for shape, m_map in raw.items():
        sub = {m: cfg for m, cfg in m_map.items() if m <= max_m}
        if sub:
            filtered[shape] = sub
    return filtered


def install_sm120_skinny_gemv() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    max_m = int(os.environ.get("QWEN4_SM120_SKINNY_MAX_M", "16"))

    import torch
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        shape_dynamic_skinny_gemm,
    )
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as llg
    from vllm.models.qwen4_exp.nvidia import model as q4_model
    from vllm.platforms import current_platform

    plans = _build_sm120_plans(max_m)
    llg.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(12, 0)] = plans

    def patched_enable(module, dtype):
        cap = current_platform.get_device_capability()
        active_plans = llg.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(cap, {})
        if dtype != torch.bfloat16 or not active_plans:
            return
        if not shape_dynamic_skinny_gemm.is_available():
            return

        warmup_configs = set()
        wrapped = Counter()
        skipped = Counter()

        for child in module.modules():
            is_linear = (
                isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
            )
            is_head = (
                isinstance(child, ParallelLMHead)
                and type(child.quant_method)
                in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            )
            if not (is_linear or is_head):
                continue
            weight = getattr(child, "weight", None)
            if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
                continue
            sh = (int(weight.shape[0]), int(weight.shape[1]))
            plan = active_plans.get(sh)
            if plan is None:
                skipped[sh] += 1
                continue
            if is_linear:
                child.quant_method = llg.Qwen4ExpLowLatencyLinearMethod()
            else:
                if type(child.quant_method) is UnquantizedLinearMethod:
                    child.quant_method = llg.Qwen4ExpLowLatencyLinearMethod()
                else:
                    child.quant_method = llg.Qwen4ExpLowLatencyEmbeddingMethod()
            wrapped[sh] += 1
            warmup_configs.update(plan.values())

        if warmup_configs:
            shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)

        print(
            f"[SM120SkinnyGEMV] Wrapped {sum(wrapped.values())} layers "
            f"(cap={cap}, max_m={max_m}, warmup_cfgs={len(warmup_configs)}): "
            f"{dict(sorted(wrapped.items()))}",
            flush=True,
        )
        if skipped:
            print(
                f"[SM120SkinnyGEMV] Unwrapped BF16 linear shapes: {dict(sorted(skipped.items()))}",
                flush=True,
            )

    llg.enable_qwen4_exp_low_latency_gemm = patched_enable
    q4_model.enable_qwen4_exp_low_latency_gemm = patched_enable
    print(f"[SM120SkinnyGEMV] Installed (shapes={len(plans)}, max_m={max_m})", flush=True)
