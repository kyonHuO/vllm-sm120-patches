#!/usr/bin/env python3
"""Reproduction benchmark for the SM120 patches.

Measures, against an OpenAI-compatible endpoint (vLLM directly, or via
LiteLLM as in the reported setup):

  * single-stream decode throughput (n=1, several runs, median reported)
  * one parallel point (N concurrent streams, per-stream and aggregate)

Methodology matches the reported numbers: streaming responses,
temperature=0, `min_tokens` set equal to `max_tokens` so every run
generates the full token budget, decode tok/s computed as
completion_tokens / (elapsed - TTFT).

Usage:
    BENCH_API_KEY=... python3 bench/bench.py \
        --base-url http://127.0.0.1:4000/v1 --model qwen4-fast

    # straight against a vLLM server:
    BENCH_API_KEY=... python3 bench/bench.py \
        --base-url http://127.0.0.1:8000/v1 --model qwen4 \
        --runs 3 --tokens 512 --parallel 16 --parallel-tokens 256
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.request

PROMPT = (
    "Write a long, detailed essay about the history and future of "
    "artificial intelligence, covering major milestones, key researchers, "
    "and societal impact. Be thorough and write at length."
)


def stream_chat(base_url: str, model: str, api_key: str, prompt: str,
                max_tokens: int, timeout: int = 600) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
    )
    t0 = time.time()
    ttft = None
    usage = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.time()
                    n_chunks += 1
    elapsed = time.time() - t0
    completion = (usage or {}).get("completion_tokens")
    if completion is None:
        completion = n_chunks
    ttft_s = (ttft - t0) if ttft else 0.0
    decode_window = max(0.01, elapsed - ttft_s)
    return {
        "elapsed": elapsed,
        "ttft": ttft_s,
        "completion_tokens": completion,
        "decode_tps": completion / decode_window,
        "overall_tps": completion / elapsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:4000/v1")
    ap.add_argument("--model", default="qwen4-fast")
    ap.add_argument("--api-key-env", default="BENCH_API_KEY")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--parallel-tokens", type=int, default=256)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(f"error: set ${args.api_key_env} to your API key", file=sys.stderr)
        return 2

    # sanity
    r = stream_chat(args.base_url, args.model, api_key,
                    "Say hello in one short sentence.", 32)
    print(f"sanity ok (completion_tokens={r['completion_tokens']})")

    # single-stream
    decodes, overalls = [], []
    for i in range(args.runs):
        r = stream_chat(args.base_url, args.model, api_key, PROMPT, args.tokens)
        decodes.append(r["decode_tps"])
        overalls.append(r["overall_tps"])
        print(f"n=1 run{i}: decode={r['decode_tps']:.1f} tok/s "
              f"overall={r['overall_tps']:.1f} tok/s "
              f"ttft={r['ttft']:.2f}s tokens={r['completion_tokens']}")
        time.sleep(2)
    print(f"n=1 median: decode={statistics.median(decodes):.1f} tok/s "
          f"overall={statistics.median(overalls):.1f} tok/s")

    # one parallel point
    n = args.parallel
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(
            lambda i: stream_chat(args.base_url, args.model, api_key,
                                  PROMPT + f" (version {i})",
                                  args.parallel_tokens),
            range(n),
        ))
    wall = time.time() - t0
    per_stream = [r["decode_tps"] for r in results]
    total_tokens = sum(r["completion_tokens"] for r in results)
    print(f"n={n}: per-stream decode median={statistics.median(per_stream):.1f} "
          f"min={min(per_stream):.1f} tok/s, "
          f"aggregate(wall)={total_tokens / wall:.1f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
