"""Multi-turn dialog benchmark.

We simulate N concurrent sessions that interleave. The critical ordering
is: we complete Turn t for ALL sessions before starting Turn t+1 for any
session. This guarantees that by the time a given session comes back for
its next turn, many OTHER sessions have used the cache, potentially
evicting this session's prefix from GPU.

A session's turn is:
   [system] + [doc] + [turn_1_user, turn_1_assistant, ...,
                       turn_t_user]

So the "prefix" grows monotonically within a session, and the ideal
engine should retain all of it across turns.

Outputs:
  results/multi_turn_<tag>.json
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
    multi_turn_session_turns,
    compose_prompt_ids,
)

from random import randint, seed


def main():
    seed(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str,
                    default="/data/huggingface/Qwen3-8B",
                    help="path to model dir (HF format)")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--num-sessions", type=int, default=10)
    ap.add_argument("--turns-per-session", type=int, default=5)
    ap.add_argument("--doc-tokens-per-session", type=int, default=8_000)
    ap.add_argument("--system-tokens", type=int, default=1_000)
    ap.add_argument("--max-completion-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=32_000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)

    # Week 2 knobs
    ap.add_argument("--cpu-cache-gb", type=float, default=0.0,
                    help="pinned CPU KV pool in GB. 0 disables CPU tier.")
    ap.add_argument("--cache-aware", dest="cache_aware", action="store_true")
    ap.add_argument("--no-cache-aware", dest="cache_aware", action="store_false")
    ap.set_defaults(cache_aware=False)

    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[multi_turn] loading model from {args.model}")
    print(f"[multi_turn] cpu_cache_gb={args.cpu_cache_gb}  "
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
    docs = build_documents(
        llm.tokenizer, num_docs=args.num_sessions,
        tokens_per_doc=args.doc_tokens_per_session, seed=args.seed,
    )
    all_turns = [
        multi_turn_session_turns(
            llm.tokenizer, num_turns=args.turns_per_session, seed=args.seed + s
        )
        for s in range(args.num_sessions)
    ]
    sess_history: list[list[int]] = [[] for _ in range(args.num_sessions)]

    # temperature=0 for reproducible A/B runs; we compare KV mgmt, not quality.
    params = SamplingParams(temperature=0.1, max_tokens=args.max_completion_tokens)

    llm.reset_stats()
    t_wall_start = time.time()
    per_request = []

    for turn_idx in range(args.turns_per_session):
        order = list(range(args.num_sessions))
        random.Random(args.seed + turn_idx).shuffle(order)
        for s in order:
            user_msg = all_turns[s][turn_idx]
            prompt_ids = compose_prompt_ids(
                sys_ids, docs[s].token_ids, sess_history[s], user_msg,
            )
            t0 = time.time()
            out = llm.generate([prompt_ids], params, use_tqdm=False)[0]
            t1 = time.time()

            snap = llm.get_stats()
            per_request.append({
                "turn_idx": turn_idx,
                "session_id": s,
                "prompt_tokens": out["num_prompt_tokens"],
                "completion_tokens": out["num_completion_tokens"],
                "cached_at_start": out["cached_tokens_at_start"],
                "cached_frac": (
                    out["cached_tokens_at_start"] / out["num_prompt_tokens"]
                    if out["num_prompt_tokens"] else 0
                ),
                "ttft_s": out["ttft_s"],
                "latency_s": out["latency_s"],
                "wall_elapsed_s": t1 - t0,
                "running_hit_rate": snap["cache_hit_rate"],
                "running_gpu_hit_rate": snap.get("gpu_hit_rate", 0),
                "running_cpu_hit_rate": snap.get("cpu_hit_rate", 0),
                "running_gpu_evictions": snap.get("gpu_evictions", 0),
                "running_cpu_evictions": snap.get("cpu_evictions", 0),
                "running_swap_ins": snap.get("swap_in_events", 0),
            })

            sess_history[s].extend(user_msg)
            sess_history[s].extend(out["token_ids"])

        fs = llm.get_stats()
        print(f"[multi_turn] turn {turn_idx} done  "
              f"hit={fs['cache_hit_rate']:.2%} "
              f"(gpu={fs.get('gpu_hit_rate', 0):.2%} "
              f"cpu={fs.get('cpu_hit_rate', 0):.2%})  "
              f"evict(gpu={fs.get('gpu_evictions', 0)} "
              f"cpu={fs.get('cpu_evictions', 0)})  "
              f"swap_in={fs.get('swap_in_events', 0)}")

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
    out_path = os.path.join(args.output_dir, f"multi_turn_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"\n[multi_turn] wrote {out_path}")
    print(f"[multi_turn] wall={t_wall_end - t_wall_start:.1f}s  "
          f"hit_rate={final_stats['cache_hit_rate']:.2%}")

if __name__ == "__main__":
    main()
