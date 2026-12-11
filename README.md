# vllm-sm120-patches

Runtime patches that speed up **Qwen4-35B-A3B (NVFP4)** serving on a single
**NVIDIA RTX 5090 (SM120)** under vLLM: **148 → 191 tok/s** single-stream
decode in the same-machine A/B series, with no regression at 16/32-way
parallelism or on long-context prefill, and the full ~1.03M-token KV cache
retained.

> **日本語要約**: RTX 5090（SM120）1枚で Qwen4-35B-A3B（NVFP4）を vLLM で
> 動かすための実行時パッチ集です。①MoE の計算バックエンドをバッチサイズ
> （M≦16）で FlashInfer B12x と Cutlass の間でステップごとに切り替える
> ディスパッチャと、②小バッチで律速になる BF16 密層の GEMV に SM120 向け
> CuTe-DSL Skinny-GEMM プランを登録するパッチの2つで、単体デコードを
> 同一環境の A/B 実測で 148 → 191 tok/s まで引き上げました（独立実測でも
> 191.2 tok/s を確認）。対象は下記要件の環境に限定されます。

## What is in here

| File | Role |
| --- | --- |
| `patches/hybrid_sm120_moe.py` | **Hybrid MoE dispatcher.** Monkeypatches vLLM's `ModelOptNvFp4FusedMoE` so that, per forward step, batches with `M <= QWEN4_HYBRID_MOE_MAX_TOKENS` (16) run on FlashInfer's **B12x** MoE backend and everything else (larger batches, prefill) stays on **FlashInfer Cutlass**. All layers share one B12x static/dynamic workspace (~460 MiB saved, CUDA-graph friendly). |
| `patches/sm120_skinny_gemv.py` | **SM120 Skinny-GEMV plans.** Registers cold-L2-swept CuTe-DSL `SkinnyGemmConfig` plans for compute capability **(12, 0)** into vLLM's `qwen4_exp` low-latency GEMM table, covering all 12 BF16 linear shapes of Qwen4-35B-A3B (273 wrapped modules, including the LM head), for `M <= QWEN4_SM120_SKINNY_MAX_M` (16). Larger `M` falls straight through to `F.linear` (cuBLASLt) with zero extra workspace. |
| `patches/sitecustomize.py` | Startup hook. When the directory is on `PYTHONPATH`, Python imports this module automatically and it installs both patches, gated by the environment variables below. Install failures are logged, never fatal. |
| `bench/bench.py` | Reproduction benchmark (single-stream + one parallel point) against any OpenAI-compatible endpoint. |
| `install.sh` | Copies the three patch files into a target directory and prints the wiring. |
| `examples/compose.snippet.yaml` | Sanitized compose excerpt showing the mount + environment (no secrets). |

## Requirements

These patches are deliberately narrow. They were developed and measured
against exactly this stack:

- **GPU:** NVIDIA GeForce RTX 5090, 32 GB (SM120, compute capability 12.0)
- **vLLM:** the `qwen4` development build `0.1.dev26393+gf247de72b`
  (image `vllm/vllm-openai:qwen4`, build commit
  `f247de72ba79b767ef778ec3b8ae042f77f56c13`), PyTorch `2.14.0+cu132`,
  CUDA 13.2
- **Model:** Qwen4-35B-A3B NVFP4 checkpoint
  (`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`), served with NVFP4 KV cache
- **FlashInfer** with the B12x MoE backend available
  (`vllm.utils.flashinfer.has_flashinfer_b12x_moe()` must be true)

The patches monkeypatch vLLM internals (private classes and the
`qwen4_exp` GEMM plan table), so they are expected to break on other vLLM
versions. Do not use them on a different model: the GEMV plan table is
keyed to Qwen4-35B-A3B's exact weight shapes.

## Install

```sh
sh install.sh /path/to/engine_patches
```

Then mount that directory into the vLLM container and set:

```yaml
volumes:
  - /path/to/engine_patches:/engine_patches:ro
environment:
  PYTHONPATH: "/engine_patches"
  QWEN4_HYBRID_MOE_FORCE_INSTALL: "1"
  QWEN4_HYBRID_MOE_MAX_TOKENS: "16"   # dispatch threshold (tokens per step)
  QWEN4_HYBRID_MOE_DECODE_ONLY: "0"  # 1 = also require pure-decode steps
  QWEN4_SM120_SKINNY_GEMV: "1"
  QWEN4_SM120_SKINNY_MAX_M: "16"     # GEMV plans apply up to this M
```

Restart the engine. A successful install prints, at startup:

```
[HybridSM120MoE] Installed (dispatch_max=16, decode_only=False)
[SM120SkinnyGEMV] Installed (shapes=12, max_m=16)
[SM120SkinnyGEMV] Wrapped 273 layers (cap=DeviceCapability(major=12, minor=0), max_m=16, ...)
```

Rollback is one step: remove the mount / environment variables (or the
whole `engine_patches` directory from `PYTHONPATH`) and restart.

## Measured results

Same machine (RTX 5090, production compose configuration), streaming,
temperature 0, full-length generations; decode tok/s =
completion tokens / (elapsed − TTFT). Same-seed A/B series:

| Configuration | n=1 decode | 84K prefill (warm) | 260K prefill | 16-parallel / stream | 32-parallel / stream |
| --- | --- | --- | --- | --- | --- |
| Tuned stock ("Clean Prod") | 148.2 tok/s | 7.02 s | 21.07 s | 90.0 | 78.6 |
| + Hybrid MoE dispatch | 168.9 (+14%) | 5.99 s | 17.91 s | 92.9 | 79.0 |
| + SM120 Skinny-GEMV (this repo) | **188.1** | — | — | — | — |

A separate re-measurement of the final build through LiteLLM gave:

- **n=1 decode: median 191.2 tok/s** (3 runs, 512 output tokens each)
- 16-parallel: per-stream decode median 106.4 tok/s
- 32-parallel: per-stream decode median 86.6 tok/s
- 84K-token prefill TTFT: 6.32 s
- KV cache capacity unchanged: 1,026,250 tokens; idle VRAM 30,798 MiB

Reproduce with:

```sh
BENCH_API_KEY=... python3 bench/bench.py \
    --base-url http://127.0.0.1:4000/v1 --model qwen4-fast
```

Context for the headline number: ~190 tok/s is at the top of the
published range for this model class on one RTX 5090 **without**
speculative decoding (published results cluster around 160–193 tok/s).
Numbers far above that (267+) all use MTP / speculative decoding, which
this configuration deliberately does not: the earlier speculative setup
consumed KV capacity per request and capped useful concurrency, which is
the wrong trade for a multi-user API service.

## Honest scope notes

- **Overlap with upstream.** vLLM PR
  [#71869](https://github.com/vllm-project/vllm/pull/71869) (merged
  2026-12-06) added SM120 entries to the same `qwen4_exp` GEMM plan table
  for this model, covering the same shapes including the LM head. The
  plan *registration* idea is therefore upstream's as much as ours; the
  configs here were swept independently under a cold-L2 (140 MB flush)
  methodology, but upstream should be treated as the canonical source
  going forward. What remains original here is the integration as a
  whole and the per-shape config choices.
- **The dispatch pattern has a precedent.** Token-count-based
  dual-backend MoE dispatch over a shared weight layout was published
  earlier as ZenMoE (on SGLang, same GPU and model family). The vLLM
  integration in `hybrid_sm120_moe.py` — zero-copy scale-layout bridging
  between the B12x and Cutlass paths plus a workspace shared by all
  layers — is, to our knowledge, not something vLLM ships.
- **Microbenchmark vs end-to-end.** The isolated GEMV microbenchmark
  improved by 1.69 ms/step (5.05 → 3.36 ms at M=1, cold L2), while the
  realized end-to-end gain is ≈0.60 ms/step (~35% transfer). The gap is
  consistent with the cold-L2 scope of the microbenchmark; the two
  numbers should not be quoted as if they were the same measurement.
- **Accuracy verification is behavioral, not logit-level.** Correctness
  was checked with long-context recall/calculation probes (5/5 at 84K
  and 260K) and short-inference spot checks. A logit-level equivalence
  check between the B12x and Cutlass MoE paths has **not** been done.
- **Not a new engine.** This is a tuning contribution plus kernel-plan
  integration for one model on one GPU architecture — useful if you run
  exactly this stack, not a general SM120 solution.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

Note: these patches are derived from, and monkeypatch, the internals of
vLLM (itself Apache-2.0). Portions of the mechanism (the CuTe-DSL
skinny-GEMM pipeline and the `qwen4_exp` low-latency GEMM table) are
vLLM's own; this repository only adds SM120 plan registrations, config
choices, and the dispatch/integration layer on top.
