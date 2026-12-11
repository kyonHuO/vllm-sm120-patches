import os
if os.environ.get("QWEN4_HYBRID_MOE_MAX_TOKENS") or os.environ.get("QWEN4_HYBRID_MOE_FORCE_INSTALL") == "1":
    try:
        import hybrid_sm120_moe
        hybrid_sm120_moe.install_hybrid_sm120_moe()
    except Exception as e:
        print(f"[HybridSM120MoE] Failed to install: {e}", flush=True)

if os.environ.get("QWEN4_SM120_SKINNY_GEMV") == "1":
    try:
        import sm120_skinny_gemv
        sm120_skinny_gemv.install_sm120_skinny_gemv()
    except Exception as e:
        print(f"[SM120SkinnyGEMV] Failed to install: {e}", flush=True)
