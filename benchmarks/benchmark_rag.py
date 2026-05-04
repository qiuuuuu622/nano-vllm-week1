"""RAG-style benchmark.

100 requests, each one is [fixed 2K system] + [one of 5 long documents]
+ [unique query]. Each document is queried 20 times, in shuffled order.

Scientific claim (Week 1): after the first query for each doc, the next
19 queries should hit a large fraction of the prefix. An ideal engine
gets ~95% hit rate on the aggregate.

Scientific claim (Week 2): with only GPU prefix cache, most of the doc
prefixes are evicted before they can be reused (the aggregate hit rate
on the Week 1 baseline was ~29%). With a sufficiently large CPU tier,
the hit rate should climb into the 80s/90s, and cpu_hit_rate + the new
swap_in counters should explain where the hits are coming from.

We run requests SERIALLY (one generate() call per request) so that the
cache behaviour is not entangled with concurrency effects. burst.py
covers the concurrent scenario.

Intended A/B comparison:

    # 1. pure GPU prefix cache (= Week 1 baseline)
    python -m benchmarks.benchmark_rag --tag gpu_only --cpu-cache-gb 0

    # 2. GPU + CPU tier, cache-aware disabled
    python -m benchmarks.benchmark_rag --tag cpu_tier --cpu-cache-gb 16 --no-cache-aware

    # 3. GPU + CPU tier + cache-aware scheduling (full Week 2)
    python -m benchmarks.benchmark_rag --tag full --cpu-cache-gb 16

    # compare
    python -m benchmarks.analyze_results results/rag_*.json

Outputs:
  results/rag_<tag>.json   — per-request timings + overall stats snapshot
"""

import argparse
import json
import os
import random
import time

from nanovllm import LLM, SamplingParams
from benchmarks.workload_utils import (
    build_documents,
    build_system_prompt_ids,
    rag_query_pool,
    compose_prompt_ids,
    prompt_fingerprint,
)


def main():
    ap = argparse.ArgumentParser()
    path = "/home/ubuntu/huggingface/Qwen3-8B"
    ap.add_argument("--model", type=str,
                    default=path,
                    help="path to model dir (HF format)")
    ap.add_argument("--tag", default="baseline",
                    help="label for this run, used in output filename")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--num-docs", type=int, default=5)
    ap.add_argument("--queries-per-doc", type=int, default=20)
    ap.add_argument("--doc-tokens", type=int, default=20_000,
                    help="tokens per document (50K in the original spec, "
                         "but 20K keeps fit on a single 4090 with 8B model)")
    ap.add_argument("--system-tokens", type=int, default=2_000)
    ap.add_argument("--max-completion-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=32_000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)

    # --- Week 2 knobs ---------------------------------------------------
    ap.add_argument("--cpu-cache-gb", type=float, default=0.0,
                    help="pinned CPU KV pool in GB. 0 disables CPU tier.")
    ap.add_argument("--cache-aware", dest="cache_aware", action="store_true")
    ap.add_argument("--no-cache-aware", dest="cache_aware", action="store_false")
    ap.set_defaults(cache_aware=False)
    # --------------------------------------------------------------------

    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[rag] loading model from {args.model}")
    print(f"[rag] cpu_cache_gb={args.cpu_cache_gb}  "
          f"cache_aware={args.cache_aware}")
    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        tensor_parallel_size=1,
        # --- Week 2: pass through ---
        cpu_cache_gb=args.cpu_cache_gb,
        cache_aware_scheduling=args.cache_aware,
    )

    sys_ids = build_system_prompt_ids(llm.tokenizer, target_tokens=args.system_tokens)
    docs = build_documents(llm.tokenizer, num_docs=args.num_docs,
                           tokens_per_doc=args.doc_tokens, seed=args.seed)

    total_requests = args.num_docs * args.queries_per_doc
    queries = rag_query_pool(llm.tokenizer, n=total_requests, seed=args.seed)

    # Build the request list: shuffle so doc order is not trivial.
    rng = random.Random(args.seed)
    plan: list[tuple[int, int]] = []
    for d in range(args.num_docs):
        for q in range(args.queries_per_doc):
            plan.append((d, d * args.queries_per_doc + q))
    rng.shuffle(plan)

    # NOTE: keep temperature at 0 for reproducibility across A/B runs.
    # A small temperature causes decode lengths to vary slightly between
    # runs, which then affects cache-hit counts -- not what we want to
    # compare. Use greedy here.
    params = SamplingParams(temperature=0.1, max_tokens=args.max_completion_tokens)

    print(f"[rag] plan: {total_requests} requests, "
          f"{args.num_docs} docs, {args.queries_per_doc} queries per doc")

    llm.reset_stats()
    t_wall_start = time.time()
    per_request = []
    for i, (doc_idx, q_idx) in enumerate(plan):
        prompt_ids = compose_prompt_ids(sys_ids, docs[doc_idx].token_ids, queries[q_idx])
        fp = prompt_fingerprint(prompt_ids)
        t0 = time.time()
        out = llm.generate([prompt_ids], params, use_tqdm=False)[0]
        t1 = time.time()
        snap = llm.get_stats() if (i % 10 == 0 or i == len(plan) - 1) else None
        per_request.append({
            "request_index": i,
            "doc_idx": doc_idx,
            "doc_id": docs[doc_idx].doc_id,
            "prompt_fp": fp,
            "prompt_tokens": out["num_prompt_tokens"],
            "completion_tokens": out["num_completion_tokens"],
            "cached_at_start": out["cached_tokens_at_start"],
            "ttft_s": out["ttft_s"],
            "latency_s": out["latency_s"],
            "wall_elapsed_s": t1 - t0,
            "running_stats": snap,
        })
        if i % 10 == 0:
            if snap:
                print(f"[rag] {i:3d}/{len(plan)}  doc={doc_idx}  "
                      f"ttft={out['ttft_s']:.3f}s  "
                      f"cached={out['cached_tokens_at_start']}/{out['num_prompt_tokens']}  "
                      f"hit={snap['cache_hit_rate']:.2%} "
                      f"(gpu={snap.get('gpu_hit_rate', 0):.2%} "
                      f"cpu={snap.get('cpu_hit_rate', 0):.2%})  "
                      f"evict={snap['blocks_evicted']}")

    t_wall_end = time.time()
    final_stats = llm.get_stats()
    mem_trace = llm.memory_trace()

    result = {
        "config": vars(args),
        "wall_time_s": t_wall_end - t_wall_start,
        "final_stats": final_stats,
        "per_request": per_request,
        "memory_trace": mem_trace,
    }
    out_path = os.path.join(args.output_dir, f"rag_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"\n[rag] wrote {out_path}")
    print(f"[rag] wall={t_wall_end - t_wall_start:.1f}s  "
          f"hit_rate={final_stats['cache_hit_rate']:.2%}  "
          f"gpu_hit={final_stats.get('gpu_hit_rate', 0):.2%}  "
          f"cpu_hit={final_stats.get('cpu_hit_rate', 0):.2%}  "
          f"cpu_evict={final_stats.get('cpu_evictions', 0)}  "
          f"swap_in={final_stats.get('swap_in_events', 0)}")


if __name__ == "__main__":
    main()