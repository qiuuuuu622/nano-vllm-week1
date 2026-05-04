# benchmarks/benchmark_swap_vs_recompute.py
"""
Benchmark: when is CPU KV swap faster than recomputation?

This script compares:

    1. H2D swap-in time:
        CPU pinned KV cache -> GPU KV cache

    2. D2H writeback time:
        GPU KV cache -> CPU pinned KV cache

    3. Recompute time:
        full model prefill forward on prefix_len tokens

Decision rule:

    swap_effective_ms =
        h2d_ms
        + d2h_ms / reuse_count
        + swap_overhead_ms

    swap is beneficial if:

        swap_effective_ms < recompute_ms

Why include D2H / reuse_count?

In a CPU-canonical two-tier KV cache, new GPU KV blocks must eventually
be written back to CPU. If a prefix is reused many times, that writeback
cost is amortized. If it is never reused, CPU canonicalization is pure cost.
"""

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch
from transformers import AutoConfig, AutoModelForCausalLM


@dataclass
class Row:
    prefix_len: int
    num_blocks: int
    kv_mb: float
    h2d_ms: float
    d2h_ms: float
    recompute_ms: float
    swap_effective_ms: float
    speedup: float
    decision: str


def parse_dtype(name: str):
    name = name.lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def cuda_event_time_ms(fn, warmup: int, repeat: int) -> float:
    # Warmup
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sum(times) / len(times)


def get_model_kv_shape_params(config, tp_size: int):
    num_layers = int(config.num_hidden_layers)
    num_attention_heads = int(config.num_attention_heads)

    if hasattr(config, "num_key_value_heads") and config.num_key_value_heads is not None:
        num_kv_heads = int(config.num_key_value_heads)
    else:
        num_kv_heads = num_attention_heads

    if hasattr(config, "head_dim") and config.head_dim is not None:
        head_dim = int(config.head_dim)
    else:
        head_dim = int(config.hidden_size) // num_attention_heads

    assert num_kv_heads % tp_size == 0, (
        f"num_key_value_heads={num_kv_heads} must be divisible by tp_size={tp_size}"
    )

    return {
        "num_layers": num_layers,
        "num_kv_heads_per_rank": num_kv_heads // tp_size,
        "head_dim": head_dim,
    }


def allocate_kv_tensors(
    *,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
):
    """
    Shape matches your nano-vLLM KV layout:

        (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)

    2 means K and V.
    """
    cpu = torch.empty(
        2,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads_per_rank,
        head_dim,
        dtype=dtype,
        device="cpu",
        pin_memory=True,
    )
    gpu = torch.empty_like(cpu, device="cuda")
    return cpu, gpu


def measure_transfer_times(
    *,
    kv_cpu: torch.Tensor,
    kv_gpu: torch.Tensor,
    num_blocks: int,
    warmup: int,
    repeat: int,
):
    assert kv_cpu.is_pinned()
    assert kv_gpu.is_cuda

    def h2d():
        kv_gpu[:, :, :num_blocks].copy_(kv_cpu[:, :, :num_blocks], non_blocking=True)

    def d2h():
        kv_cpu[:, :, :num_blocks].copy_(kv_gpu[:, :, :num_blocks], non_blocking=True)

    h2d_ms = cuda_event_time_ms(h2d, warmup=warmup, repeat=repeat)
    d2h_ms = cuda_event_time_ms(d2h, warmup=warmup, repeat=repeat)
    return h2d_ms, d2h_ms


@torch.inference_mode()
def measure_recompute_time(
    *,
    model,
    vocab_size: int,
    prefix_len: int,
    warmup: int,
    repeat: int,
):
    # Random ids are fine for measuring compute cost.
    # Avoid special token dependency.
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(1, prefix_len),
        dtype=torch.long,
        device="cuda",
    )
    attention_mask = torch.ones_like(input_ids, device="cuda")

    def forward():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        # Touch logits lightly to avoid lazy behavior.
        _ = out.logits[:, -1, :]

    return cuda_event_time_ms(forward, warmup=warmup, repeat=repeat)


def fmt(x: float) -> str:
    return f"{x:9.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument(
        "--prefix-lens",
        type=int,
        nargs="+",
        default=[256, 512, 1024, 2048, 4096, 8192, 12288, 16384],
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--reuse-count",
        type=int,
        default=1,
        help="How many future reuses amortize one D2H writeback. "
             "Use 1 for conservative estimate, 5/10 for RAG repeated prefixes.",
    )
    parser.add_argument(
        "--swap-overhead-ms",
        type=float,
        default=0.05,
        help="Extra overhead for metadata, event wait, scheduling, etc.",
    )
    parser.add_argument("--output", type=str, default="results/swap_vs_recompute.json")
    parser.add_argument("--max-blocks-buffer", type=int, default=0)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    dtype = parse_dtype(args.dtype)
    torch.set_default_dtype(dtype)
    torch.cuda.set_device(0)

    print(f"[load] model={args.model}")
    print(f"[cfg] dtype={args.dtype}, tp_size={args.tp_size}, block_size={args.block_size}")
    print(f"[cfg] reuse_count={args.reuse_count}, swap_overhead_ms={args.swap_overhead_ms}")

    config = AutoConfig.from_pretrained(args.model)
    kv_params = get_model_kv_shape_params(config, args.tp_size)

    print("[kv]", kv_params)

    max_prefix_len = max(args.prefix_lens)
    max_blocks = math.ceil(max_prefix_len / args.block_size) + args.max_blocks_buffer

    kv_cpu, kv_gpu = allocate_kv_tensors(
        num_layers=kv_params["num_layers"],
        num_blocks=max_blocks,
        block_size=args.block_size,
        num_kv_heads_per_rank=kv_params["num_kv_heads_per_rank"],
        head_dim=kv_params["head_dim"],
        dtype=dtype,
    )

    kv_bytes_per_block = (
        2
        * kv_params["num_layers"]
        * args.block_size
        * kv_params["num_kv_heads_per_rank"]
        * kv_params["head_dim"]
        * torch.empty((), dtype=dtype).element_size()
    )

    print(f"[kv] bytes_per_block={kv_bytes_per_block / 1024 / 1024:.3f} MB")
    print(f"[kv] max_blocks={max_blocks}, max_kv={kv_cpu.numel() * kv_cpu.element_size() / 1024**3:.2f} GB pinned CPU")

    print("[load] loading HF model for recompute benchmark...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="cuda",
    )
    model.eval()

    rows: list[Row] = []

    for prefix_len in args.prefix_lens:
        num_blocks = math.ceil(prefix_len / args.block_size)
        kv_mb = kv_bytes_per_block * num_blocks / 1024 / 1024

        print(f"\n[bench] prefix_len={prefix_len}, blocks={num_blocks}, kv={kv_mb:.1f} MB")

        h2d_ms, d2h_ms = measure_transfer_times(
            kv_cpu=kv_cpu,
            kv_gpu=kv_gpu,
            num_blocks=num_blocks,
            warmup=args.warmup,
            repeat=args.repeat,
        )

        # Clear cache a bit before model forward.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        recompute_ms = measure_recompute_time(
            model=model,
            vocab_size=int(config.vocab_size),
            prefix_len=prefix_len,
            warmup=args.warmup,
            repeat=args.repeat,
        )

        swap_effective_ms = h2d_ms + d2h_ms / max(args.reuse_count, 1) + args.swap_overhead_ms

        speedup = recompute_ms / swap_effective_ms if swap_effective_ms > 0 else float("inf")
        decision = "SWAP" if swap_effective_ms < recompute_ms else "RECOMPUTE"

        row = Row(
            prefix_len=prefix_len,
            num_blocks=num_blocks,
            kv_mb=kv_mb,
            h2d_ms=h2d_ms,
            d2h_ms=d2h_ms,
            recompute_ms=recompute_ms,
            swap_effective_ms=swap_effective_ms,
            speedup=speedup,
            decision=decision,
        )
        rows.append(row)

        print(
            f"  h2d={h2d_ms:.3f} ms, "
            f"d2h={d2h_ms:.3f} ms, "
            f"recompute={recompute_ms:.3f} ms, "
            f"swap_eff={swap_effective_ms:.3f} ms, "
            f"speedup={speedup:.2f}x, "
            f"{decision}"
        )

    print("\n=== Summary ===")
    print(
        f"{'prefix':>8} {'blocks':>7} {'kv_MB':>10} "
        f"{'H2D_ms':>10} {'D2H_ms':>10} {'recomp_ms':>12} "
        f"{'swap_eff':>12} {'speedup':>9} {'decision':>10}"
    )
    for r in rows:
        print(
            f"{r.prefix_len:8d} {r.num_blocks:7d} {r.kv_mb:10.1f} "
            f"{fmt(r.h2d_ms)} {fmt(r.d2h_ms)} {fmt(r.recompute_ms)} "
            f"{fmt(r.swap_effective_ms)} {r.speedup:9.2f} {r.decision:>10}"
        )

    threshold = next((r.prefix_len for r in rows if r.decision == "SWAP"), None)
    if threshold is None:
        print("\n[threshold] No tested prefix length benefits from swap.")
    else:
        print(f"\n[threshold] swap starts to win at about prefix_len >= {threshold} tokens.")

    result = {
        "model": args.model,
        "tp_size": args.tp_size,
        "block_size": args.block_size,
        "dtype": args.dtype,
        "reuse_count": args.reuse_count,
        "swap_overhead_ms": args.swap_overhead_ms,
        "kv_params": kv_params,
        "kv_bytes_per_block": kv_bytes_per_block,
        "rows": [asdict(r) for r in rows],
        "threshold_prefix_len": threshold,
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n[save] {args.output}")


if __name__ == "__main__":
    main()