#!/bin/sh
# Install the SM120 patches into a target directory.
#
# The target directory is meant to be mounted into the vLLM container
# (read-only is fine) and put on PYTHONPATH, so that Python's
# `sitecustomize` hook installs both patches at interpreter startup.
#
# Usage:
#   ./install.sh /path/to/engine_patches
#
# After copying, set the environment variables printed at the end
# (see also examples/compose.snippet.yaml) and restart the engine.
set -eu

TARGET="${1:-}"
if [ -z "$TARGET" ]; then
  echo "usage: $0 /path/to/engine_patches" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

mkdir -p "$TARGET"
cp "$SCRIPT_DIR/patches/sitecustomize.py" "$TARGET/"
cp "$SCRIPT_DIR/patches/hybrid_sm120_moe.py" "$TARGET/"
cp "$SCRIPT_DIR/patches/sm120_skinny_gemv.py" "$TARGET/"
echo "Installed patch files into: $TARGET"
ls -l "$TARGET"

cat <<'EOF'

Now wire it into your vLLM service:

  volumes:
    - /path/to/engine_patches:/engine_patches:ro
  environment:
    PYTHONPATH: "/engine_patches"
    # Hybrid MoE dispatcher (FlashInfer B12x for M <= 16, Cutlass otherwise)
    QWEN4_HYBRID_MOE_FORCE_INSTALL: "1"
    QWEN4_HYBRID_MOE_MAX_TOKENS: "16"
    QWEN4_HYBRID_MOE_DECODE_ONLY: "0"
    # SM120 Skinny-GEMV plans for the BF16 dense linears (M <= 16)
    QWEN4_SM120_SKINNY_GEMV: "1"
    QWEN4_SM120_SKINNY_MAX_M: "16"

Restart the engine and check the startup log for:
  [HybridSM120MoE] Installed (dispatch_max=16, decode_only=False)
  [SM120SkinnyGEMV] Installed (shapes=12, max_m=16)
  [SM120SkinnyGEMV] Wrapped 273 layers ...
EOF
