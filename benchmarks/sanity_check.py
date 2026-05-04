"""Sanity check: does nano-vLLM's prefix cache actually work across
successive generate() calls?

This is the prerequisite for every Week 1 benchmark. If the cache does
NOT survive between generate() calls (e.g. because of unexpected resets),
every downstream benchmark number would be meaningless.

What we do:
  1. Generate once with a long prompt. Record miss / hit counts.
  2. Reset stats.
  3. Generate again with the SAME prompt.
  4. Expect hit_rate to be ~1.0 and misses to be ~0.

Run:
  python -m benchmarks.sanity_check --model /path/to/qwen3-8b
"""

import argparse
import json
import sys

from nanovllm import LLM, SamplingParams  # nano-vllm's top-level import
from benchmarks.workload_utils import (
    build_documents, build_system_prompt_ids, compose_prompt_ids,
)
from random import randint, seed


def main():
    seed(0)
    ap = argparse.ArgumentParser()
    path = '/data/huggingface/Qwen3-8B'
    ap.add_argument("--model",type=str, default=path, help="path to model dir (HF format)")
    ap.add_argument("--max-model-len", type=int, default=32_000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--prompt-tokens", type=int, default=8_000,
                    help="how long the test prompt should be; keep < max-model-len")
    args = ap.parse_args()

    print(f"[sanity] loading model from {args.model}")
    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,          # keep it simple; no cudagraph shenanigans
        tensor_parallel_size=1,
    )

    # Build a deterministic long prompt: 2K system + ~6K doc prefix.
    sys_ids = build_system_prompt_ids(llm.tokenizer, target_tokens=2000)
    docs = build_documents(llm.tokenizer, num_docs=1,
                           tokens_per_doc=args.prompt_tokens - 2000, seed=0)
    full_ids = compose_prompt_ids(sys_ids, docs[0].token_ids)
    # keep it just under limit
    full_ids = full_ids[: args.prompt_tokens]
    print(f"[sanity] prompt length = {len(full_ids)} tokens")

    params = SamplingParams(temperature=0.6, max_tokens=8)

    # --- Run 1: cold cache. Expect misses >> hits. --------------------------
    llm.reset_stats()
    _ = llm.generate([full_ids], params, use_tqdm=False)
    stats1 = llm.get_stats()

    # --- Run 2: warm cache. Expect hit_rate ~= 1.0. ------------------------
    llm.reset_stats()
    _ = llm.generate([full_ids], params, use_tqdm=False)
    stats2 = llm.get_stats()

    print("\n[sanity] === Run 1 (cold) ===")
    print(json.dumps(
        {k: stats1[k] for k in ("cache_hits", "cache_misses",
                                "cache_hit_rate", "blocks_evicted")},
        indent=2))
    print("\n[sanity] === Run 2 (warm) ===")
    print(json.dumps(
        {k: stats2[k] for k in ("cache_hits", "cache_misses",
                                "cache_hit_rate", "blocks_evicted")},
        indent=2))

    # Pass / fail.
    ok = True
    if stats1["cache_hit_rate"] > 0.5:
        print("[sanity] WARN: run 1 cache-hit rate unexpectedly high; "
              "make sure reset_stats() was called before run 1.")
        ok = False
    if stats2["cache_hit_rate"] < 0.8:
        print("[sanity] FAIL: run 2 cache-hit rate < 0.8. Prefix cache is "
              "NOT surviving across generate() calls. Investigate "
              "block_manager.deallocate() and hash lifetime.")
        ok = False
    else:
        print(f"[sanity] PASS: run 2 hit rate = {stats2['cache_hit_rate']:.2%}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
