"""Burst benchmark: B concurrent requests arriving at the same instant.

This is the classic "20 users click submit at once" scenario. We rely on
the fact that ``llm.generate(list_of_prompts)`` submits all prompts to
the scheduler before calling step() even once; they all become pending
at t=0 from the engine's perspective.

With a single 4090 running an 8B model, the GPU KV budget is small
enough (~5 GB ~ 36K tokens with block_size=256) that B=20 requests of
20K tokens each CANNOT all prefill at once. The scheduler must choose.

What this benchmark measures:
  * Per-request TTFT distribution
  * Preemption count (should be non-zero under pressure)
  * Wall-clock total throughput
  * Memory peak

Outputs:
  results/burst_<tag>.json
"""

import argparse
import json
import os
import time

from nanovllm import LLM, SamplingParams
from benchmarks.workload_utils import (
    build_documents,
    build_system_prompt_ids,
    compose_prompt_ids,
)
from random import randint, seed


def main():
    seed(0)
    ap = argparse.ArgumentParser()
    path = "/home/ubuntu/huggingface/Qwen3-8B"

    ap.add_argument("--model", type=str, default=path, help="path to model dir (HF format)")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--num-requests", type=int, default=20)
    ap.add_argument("--prompt-tokens", type=int, default=10_000,
                    help="prompt length per request (20K in spec; tune down if OOM)")
    ap.add_argument("--system-tokens", type=int, default=500)
    ap.add_argument("--max-completion-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=16_000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--shared-prefix", action="store_true",
                    help="if set, all requests share the same document; otherwise each gets a unique one")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--cpu-cache-gb", type=float, default=0.0,
                    help="pinned CPU KV pool in GB. 0 disables CPU tier.")

    ap.add_argument("--cache-aware", dest="cache_aware", action="store_true")
    ap.add_argument("--no-cache-aware", dest="cache_aware", action="store_false")
    ap.set_defaults(cache_aware=False)

    args = ap.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[burst] loading model from {args.model}")
    print(f"[burst] cpu_cache_gb={args.cpu_cache_gb}  "
          f"cache_aware={args.cache_aware}")
    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        tensor_parallel_size=1,
        cpu_cache_gb=args.cpu_cache_gb,
        cache_aware_scheduling=args.cache_aware,
    )

    sys_ids = build_system_prompt_ids(llm.tokenizer, target_tokens=args.system_tokens)
    doc_tokens = args.prompt_tokens - args.system_tokens - 40  # leave room for query
    if args.shared_prefix:
        docs = build_documents(
            llm.tokenizer, num_docs=1, tokens_per_doc=doc_tokens, seed=args.seed,
        )
        doc_picker = lambda i: docs[0]  # noqa: E731
    else:
        docs = build_documents(
            llm.tokenizer, num_docs=args.num_requests,
            tokens_per_doc=doc_tokens, seed=args.seed,
        )
        doc_picker = lambda i: docs[i]  # noqa: E731

    prompts = []
    for i in range(args.num_requests):
        q_ids = llm.tokenizer.encode(f"Please answer briefly. (req {i})")
        prompts.append(compose_prompt_ids(sys_ids, doc_picker(i).token_ids, q_ids))

    params = SamplingParams(temperature=0.1, max_tokens=args.max_completion_tokens)

    print(f"[burst] firing {args.num_requests} prompts, "
          f"each {args.prompt_tokens} tokens, "
          f"shared_prefix={args.shared_prefix}")
    llm.reset_stats()
    t_wall_start = time.time()
    outs = llm.generate(prompts, params, use_tqdm=True)
    t_wall_end = time.time()

    per_request = []
    for i, o in enumerate(outs):
        per_request.append({
            "request_index": i,
            "prompt_tokens": o["num_prompt_tokens"],
            "completion_tokens": o["num_completion_tokens"],
            "cached_at_start": o["cached_tokens_at_start"],
            "ttft_s": o["ttft_s"],
            "latency_s": o["latency_s"],
        })

    final_stats = llm.get_stats()
    result = {
        "config": vars(args),
        "wall_time_s": t_wall_end - t_wall_start,
        "final_stats": final_stats,
        "per_request": per_request,
        "memory_trace": llm.memory_trace(),
    }
    out_path = os.path.join(args.output_dir, f"burst_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"[burst] wrote {out_path}")
    print(f"[burst] wall={t_wall_end - t_wall_start:.1f}s  "
          f"preemptions={final_stats['preemptions']}  "
          f"hit_rate={final_stats['cache_hit_rate']:.2%}")


if __name__ == "__main__":
    main()
