"""Week 3: TBT-stability benchmark.

Measures whether a long prompt arriving mid-flight disrupts the
time-between-tokens (TBT) of already-streaming users.

Setup:
  - N "online" users are submitted at t=0, each generating COMPLETION_TOKENS.
  - After WARMUP_STEPS of pure-decode progress, one "intruder" with a
    16K-token prompt is submitted.
  - We keep stepping until all requests finish.
  - Every step's duration + per-seq token-production timestamp is logged.

The critical metric: online users' TBT distribution (p50/p95/p99) over
the window where the intruder is being prefilled.

A/B comparison (same code, different knob):

    # emulate Week 2 behavior: budget so large the whole 16K prefill
    # happens in one step (chunked prefill effectively disabled).
    python -m benchmarks.benchmark_tbt_stability \\
        --tag week2_emulation \\
        --max-num-batched-tokens 32768

    # Week 3 behavior: small budget forces chunking.
    python -m benchmarks.benchmark_tbt_stability \\
        --tag week3_chunked \\
        --max-num-batched-tokens 2048

    # compare
    python -m benchmarks.analyze_tbt results/tbt_*.json
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, field

from nanovllm import LLM, SamplingParams
from benchmarks.workload_utils import (
    build_system_prompt_ids,
    rag_query_pool,
    compose_prompt_ids,
)


@dataclass
class StepLog:
    step_idx: int
    t_start: float
    duration_ms: float
    is_pure_decode: bool
    num_prefill_tokens: int
    num_decode_tokens: int
    active_seqs: int
    seqs_producing: list[int]  # seq_ids that produced a token this step


@dataclass
class TokenEvent:
    seq_id: int
    step_idx: int
    t_wall: float        # absolute wall time of step end
    t_since_prev_ms: float  # TBT: ms since this seq's previous token (or submission)


def run_benchmark(args):
    print(f"[tbt] loading model from {args.model}")
    print(f"[tbt] max_num_batched_tokens={args.max_num_batched_tokens}")
    print(f"[tbt] {args.num_online} online users x {args.online_completion} tokens")
    print(f"[tbt] intruder prompt: {args.intruder_prompt_tokens} tokens")

    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        tensor_parallel_size=1,
        cpu_cache_gb=args.cpu_cache_gb,
        cache_aware_scheduling=False,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )

    # Build prompts.
    # Online users: short-ish prompts (~200 tokens) with distinct content
    # so no inter-user prefix sharing confuses the measurement.
    online_prompts = rag_query_pool(llm.tokenizer, n=args.num_online, seed=args.seed)
    # Pad each to ~200 tokens by prefixing a small system prompt.
    short_sys = build_system_prompt_ids(llm.tokenizer, target_tokens=180)
    online_prompts = [short_sys + p for p in online_prompts]

    # Intruder: long prompt. Build a 16K-token dummy from a repeated
    # system prompt; contents don't matter, only length.
    intruder_prompt = build_system_prompt_ids(
        llm.tokenizer, target_tokens=args.intruder_prompt_tokens
    )

    online_params = SamplingParams(
        temperature=0.1, max_tokens=args.online_completion
    )
    intruder_params = SamplingParams(
        temperature=0.1, max_tokens=args.intruder_completion
    )

    # --- Submit online users at t=0 ---
    online_seq_ids: list[int] = []
    for p in online_prompts:
        sid = llm.add_request(p, online_params)
        online_seq_ids.append(sid)
    online_id_set = set(online_seq_ids)
    intruder_seq_id: int | None = None

    # --- Step loop with TBT instrumentation ---
    step_logs: list[StepLog] = []
    token_events: list[TokenEvent] = []
    last_token_time: dict[int, float] = {sid: time.perf_counter() for sid in online_seq_ids}
    per_seq_completion_counts: dict[int, int] = {sid: 0 for sid in online_seq_ids}

    t_global_start = time.perf_counter()
    step_idx = 0
    intruder_submitted = False
    intruder_submit_step = -1

    # Rough heuristic: submit intruder after a short decode warmup. We
    # want the online users to have produced ~50 tokens each before the
    # intruder arrives, so the "before" window has clean TBT samples.
    INTRUDER_AFTER_STEPS = args.intruder_after_steps

    while not llm.is_finished():
        t_step_start = time.perf_counter()

        # Inject intruder at the right moment.
        if (not intruder_submitted) and step_idx >= INTRUDER_AFTER_STEPS:
            intruder_seq_id = llm.add_request(intruder_prompt, intruder_params)
            intruder_submitted = True
            intruder_submit_step = step_idx
            last_token_time[intruder_seq_id] = t_step_start
            per_seq_completion_counts[intruder_seq_id] = 0
            print(f"[tbt] step={step_idx} intruder submitted "
                  f"(seq_id={intruder_seq_id})")

        # Do one engine step. llm_engine.step() returns (finished_outputs, num_tokens).
        # But we also need to know which seqs produced a token THIS step.
        # We snapshot num_completion_tokens before/after on the scheduler's
        # running queue.
        before_counts: dict[int, int] = {}
        for seq in llm.scheduler.running:
            before_counts[seq.seq_id] = seq.num_completion_tokens
        # Also capture seqs in waiting that might transition to running this step.
        for seq in llm.scheduler.waiting:
            before_counts[seq.seq_id] = seq.num_completion_tokens

        # Grab scheduler output indirectly by checking step's return metadata.
        _finished_outputs, num_tokens = llm.step()
        t_step_end = time.perf_counter()
        duration_ms = (t_step_end - t_step_start) * 1000

        # Detect which seqs produced a token: those whose num_completion_tokens
        # increased. This works for both still-running seqs (check
        # scheduler.running) and just-finished seqs (in finished_outputs).
        producing: list[int] = []
        # Still-running:
        for seq in llm.scheduler.running:
            prev = before_counts.get(seq.seq_id, 0)
            if seq.num_completion_tokens > prev:
                producing.append(seq.seq_id)
        # Just-finished:
        for fin in _finished_outputs:
            seq_id = fin[0]  # matches engine.step() return order
            # only count if not already counted via running loop
            if seq_id not in producing and seq_id in before_counts:
                # Completed tokens is len(fin[1])
                if len(fin[1]) > before_counts[seq_id]:
                    producing.append(seq_id)

        # Record token events with TBT.
        for sid in producing:
            prev_t = last_token_time.get(sid)
            if prev_t is not None:
                tbt_ms = (t_step_end - prev_t) * 1000
            else:
                tbt_ms = 0.0
            token_events.append(TokenEvent(
                seq_id=sid,
                step_idx=step_idx,
                t_wall=t_step_end - t_global_start,
                t_since_prev_ms=tbt_ms,
            ))
            last_token_time[sid] = t_step_end

        # Classify step. Heuristic: num_tokens > 0 in engine means prefill
        # tokens were computed; < 0 means pure decode. But with chunked
        # prefill this still works because mixed batches report positive
        # prefill tokens.
        is_pure_decode = (num_tokens < 0)
        num_prefill_tokens = max(0, num_tokens)
        num_decode_tokens = max(0, -num_tokens) if is_pure_decode else len(producing)

        step_logs.append(StepLog(
            step_idx=step_idx,
            t_start=t_step_start - t_global_start,
            duration_ms=duration_ms,
            is_pure_decode=is_pure_decode,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            active_seqs=len(llm.scheduler.running) + len(llm.scheduler.waiting),
            seqs_producing=list(producing),
        ))

        step_idx += 1

        # progress log
        if step_idx % 50 == 0:
            print(f"[tbt] step={step_idx} "
                  f"dur={duration_ms:.1f}ms "
                  f"pure_decode={is_pure_decode} "
                  f"active={len(llm.scheduler.running) + len(llm.scheduler.waiting)}")

    t_global_end = time.perf_counter()

    # --- Compute TBT summaries for online users ---
    online_tbts_before: list[float] = []
    online_tbts_during: list[float] = []
    online_tbts_after: list[float] = []

    # "during" window = from the step intruder arrives until intruder finishes prefill.
    # We can approximate: intruder is in prefill as long as there are mixed
    # steps after intruder_submit_step.
    if intruder_seq_id is not None:
        # Find the last mixed step after intruder_submit_step; treat that
        # as the end of prefill-interference window.
        prefill_end_step = intruder_submit_step
        for s in step_logs[intruder_submit_step:]:
            if not s.is_pure_decode:
                prefill_end_step = s.step_idx
    else:
        prefill_end_step = -1

    for ev in token_events:
        if ev.seq_id not in online_id_set:
            continue
        if ev.t_since_prev_ms <= 0:
            continue  # skip first token (TBT undefined)
        if intruder_submit_step < 0:
            online_tbts_before.append(ev.t_since_prev_ms)
        elif ev.step_idx < intruder_submit_step:
            online_tbts_before.append(ev.t_since_prev_ms)
        elif ev.step_idx <= prefill_end_step:
            online_tbts_during.append(ev.t_since_prev_ms)
        else:
            online_tbts_after.append(ev.t_since_prev_ms)

    def pct(lst, p):
        if not lst:
            return None
        s = sorted(lst)
        k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
        return s[k]

    summary = {
        "wall_s": t_global_end - t_global_start,
        "total_steps": step_idx,
        "intruder_submit_step": intruder_submit_step,
        "prefill_end_step": prefill_end_step,
        "online_tbt_before": {
            "n": len(online_tbts_before),
            "p50_ms": pct(online_tbts_before, 50),
            "p95_ms": pct(online_tbts_before, 95),
            "p99_ms": pct(online_tbts_before, 99),
            "max_ms": max(online_tbts_before) if online_tbts_before else None,
        },
        "online_tbt_during": {
            "n": len(online_tbts_during),
            "p50_ms": pct(online_tbts_during, 50),
            "p95_ms": pct(online_tbts_during, 95),
            "p99_ms": pct(online_tbts_during, 99),
            "max_ms": max(online_tbts_during) if online_tbts_during else None,
        },
        "online_tbt_after": {
            "n": len(online_tbts_after),
            "p50_ms": pct(online_tbts_after, 50),
            "p95_ms": pct(online_tbts_after, 95),
            "p99_ms": pct(online_tbts_after, 99),
            "max_ms": max(online_tbts_after) if online_tbts_after else None,
        },
    }
    return step_logs, token_events, summary, llm.get_stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str,
                    default="/home/ubuntu/huggingface/Qwen3-8B")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--output-dir", default="results")

    # workload
    ap.add_argument("--num-online", type=int, default=4)
    ap.add_argument("--online-completion", type=int, default=800)
    ap.add_argument("--intruder-prompt-tokens", type=int, default=16000)
    ap.add_argument("--intruder-completion", type=int, default=64)
    ap.add_argument("--intruder-after-steps", type=int, default=30,
                    help="inject intruder after this many steps (letting "
                         "online users establish a decode baseline)")

    # engine
    ap.add_argument("--max-model-len", type=int, default=32000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--cpu-cache-gb", type=float, default=0.0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048,
                    help="CHUNK SIZE. Set very large (e.g. 32768) to emulate "
                         "Week-2 (non-chunked) behavior. Set small (e.g. 2048) "
                         "for Week-3 chunked prefill.")

    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    step_logs, token_events, summary, stats = run_benchmark(args)

    print(f"\n[tbt] === SUMMARY ({args.tag}) ===")
    print(f"  wall: {summary['wall_s']:.1f}s   total steps: {summary['total_steps']}")
    print(f"  intruder submitted at step {summary['intruder_submit_step']}, "
          f"prefill done by step {summary['prefill_end_step']}")
    for window in ("before", "during", "after"):
        w = summary[f"online_tbt_{window}"]
        if w["n"] == 0:
            print(f"  online TBT ({window:6s}): no samples")
            continue
        print(f"  online TBT ({window:6s}): n={w['n']:4d}  "
              f"p50={w['p50_ms']:.1f}ms  "
              f"p95={w['p95_ms']:.1f}ms  "
              f"p99={w['p99_ms']:.1f}ms  "
              f"max={w['max_ms']:.1f}ms")

    result = {
        "config": vars(args),
        "summary": summary,
        "engine_stats": stats,
        "step_logs": [s.__dict__ for s in step_logs],
        "token_events": [e.__dict__ for e in token_events],
    }
    out_path = os.path.join(args.output_dir, f"tbt_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"\n[tbt] wrote {out_path}")


if __name__ == "__main__":
    main()