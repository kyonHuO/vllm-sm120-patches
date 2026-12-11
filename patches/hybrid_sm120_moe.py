import os
import logging
import torch

logger = logging.getLogger("qwen4_engine_lab.hybrid_sm120_moe")

_INSTALLED = False
_SHARED_BASE = {}


def install_hybrid_sm120_moe():
    global _INSTALLED
    if _INSTALLED:
        return
    max_tok_str = os.environ.get("QWEN4_HYBRID_MOE_MAX_TOKENS", "").strip()
    force_install = os.environ.get("QWEN4_HYBRID_MOE_FORCE_INSTALL", "").strip() == "1"
    if not max_tok_str and not force_install:
        return
    max_tokens = int(max_tok_str) if max_tok_str else 0
    decode_only = os.environ.get("QWEN4_HYBRID_MOE_DECODE_ONLY", "0").strip() == "1"
    if max_tokens <= 0 and not force_install:
        return

    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        nvfp4_swizzled_scale_to_cutedsl_mma_view,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.utils.flashinfer import has_flashinfer_b12x_moe
    from vllm.forward_context import get_forward_context

    _ACT_MAP = {
        MoEActivation.SILU: "silu",
        MoEActivation.GELU_TANH: "gelu_tanh",
        MoEActivation.RELU2_NO_MUL: "relu2",
    }

    orig_build = ModelOptNvFp4FusedMoE._build_moe_kernel
    orig_apply = ModelOptNvFp4FusedMoE.apply
    alloc_max_tokens = max(max_tokens, 16)

    def patched_build(self, layer):
        w1_alpha_raw = layer.w13_weight_scale_2.detach().clone().to(torch.float32)
        w2_alpha_raw = layer.w2_weight_scale_2.detach().clone().to(torch.float32)

        orig_build(self, layer)

        self._hybrid_b12x_enabled = False
        if (
            self.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTLASS
            and has_flashinfer_b12x_moe()
            and not self.moe.moe_parallel_config.use_ep
            and layer.activation in _ACT_MAP
        ):
            from flashinfer.fused_moe import B12xMoEWrapper

            self._hybrid_w1_sf_mma = nvfp4_swizzled_scale_to_cutedsl_mma_view(
                layer.w13_weight_scale
            )
            self._hybrid_w2_sf_mma = nvfp4_swizzled_scale_to_cutedsl_mma_view(
                layer.w2_weight_scale
            )
            self._hybrid_w1_alpha = w1_alpha_raw.contiguous()
            self._hybrid_w2_alpha = w2_alpha_raw.contiguous()
            self._hybrid_ones = torch.ones(
                self.moe.num_local_experts,
                device=layer.w13_weight.device,
                dtype=torch.float32,
            )
            act_str = _ACT_MAP[layer.activation]
            self._hybrid_max_tokens = max_tokens
            self._hybrid_decode_only = decode_only

            key = (
                self.moe.num_experts,
                self.moe.experts_per_token,
                self.moe.hidden_dim,
                self.moe.intermediate_size_per_partition,
                self.moe.num_local_experts,
                act_str,
                alloc_max_tokens,
            )
            base = _SHARED_BASE.get(key)
            if base is None:
                wrapper = B12xMoEWrapper(
                    num_experts=self.moe.num_experts,
                    top_k=self.moe.experts_per_token,
                    hidden_size=self.moe.hidden_dim,
                    intermediate_size=self.moe.intermediate_size_per_partition,
                    use_cuda_graph=True,
                    max_num_tokens=alloc_max_tokens,
                    num_local_experts=self.moe.num_local_experts,
                    activation=act_str,
                )
                _SHARED_BASE[key] = wrapper
                print(f"[HybridSM120MoE] Allocated base shared workspace (alloc_max={alloc_max_tokens}, dispatch_max={max_tokens}, decode_only={decode_only})", flush=True)
            else:
                wrapper = B12xMoEWrapper(
                    num_experts=self.moe.num_experts,
                    top_k=self.moe.experts_per_token,
                    hidden_size=self.moe.hidden_dim,
                    intermediate_size=self.moe.intermediate_size_per_partition,
                    use_cuda_graph=True,
                    max_num_tokens=alloc_max_tokens,
                    num_local_experts=self.moe.num_local_experts,
                    activation=act_str,
                    shared_static_workspace=base._static_workspace,
                    shared_dynamic_workspace=base._dynamic_workspace,
                    shared_output=base._moe_output,
                )
            self._hybrid_wrapper = wrapper
            self._hybrid_b12x_enabled = True

    def _is_pure_decode():
        try:
            fc = get_forward_context()
            am = fc.attn_metadata
            if am is None:
                return True
            if isinstance(am, dict):
                for v in am.values():
                    np_cnt = getattr(v, "num_prefills", None)
                    if np_cnt is not None:
                        return np_cnt == 0
                    npt = getattr(v, "num_prefill_tokens", None)
                    if npt is not None:
                        return npt == 0
            else:
                np_cnt = getattr(am, "num_prefills", None)
                if np_cnt is not None:
                    return np_cnt == 0
        except Exception:
            pass
        return True

    def patched_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        if (
            self._hybrid_max_tokens > 0
            and getattr(self, "_hybrid_b12x_enabled", False)
            and shared_experts is None
            and x.shape[0] <= self._hybrid_max_tokens
            and x.dtype == torch.bfloat16
            and (not self._hybrid_decode_only or _is_pure_decode())
        ):
            return self._hybrid_wrapper.run(
                x=x,
                w1_weight=layer.w13_weight,
                w1_weight_sf=self._hybrid_w1_sf_mma,
                w2_weight=layer.w2_weight,
                w2_weight_sf=self._hybrid_w2_sf_mma,
                token_selected_experts=topk_ids.to(torch.int32),
                token_final_scales=topk_weights,
                w1_alpha=self._hybrid_w1_alpha,
                w2_alpha=self._hybrid_w2_alpha,
                input_global_scale=self._hybrid_ones,
                fc2_input_scale=self._hybrid_ones,
            )
        return orig_apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        )

    ModelOptNvFp4FusedMoE._build_moe_kernel = patched_build
    ModelOptNvFp4FusedMoE.apply = patched_apply
    _INSTALLED = True
    print(f"[HybridSM120MoE] Installed (dispatch_max={max_tokens}, decode_only={decode_only})", flush=True)
