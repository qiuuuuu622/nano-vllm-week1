# benchmarks/bench_kv_contiguous_copy.py
"""
KV contiguous copy benchmark.

Purpose:
    Measure the upper-bound transfer bandwidth of a contiguous KV tensor
    with the same shape as nano-vLLM KV cache.

This is the second-layer benchmark:

    Layer 1: raw contiguous bytes copy
        CPU pinned uint8 buffer <-> GPU uint8 buffer

    Layer 2: KV contiguous tensor copy  <-- this file
        CPU pinned KV tensor <-> GPU KV tensor

    Layer 3: KV slot-wise copy
        copy kv[:, :, slot] one block at a time, matching BlockManager path

This benchmark does NOT test:
    - slot-wise block copy
    - non-contiguous slicing like kv[:, :, :num_blocks] from a larger tensor
    - model prefill recomputation
    - scheduler / BlockManager / event wait overhead

KV layout used here:
    (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)

where:
    2 = K and V
"""

import argparse
import gc
import math
import statistics
from dataclasses import dataclass

import torch


@dataclass
class Result:
    prefix_len: int
    num_blocks: int
    kv_mb: float
    h2d_mean_ms: float
    h2d_min_ms: float
    h2d_p90_ms: float
    h2d_bw_mean_gbps: float
    h2d_bw_min_gbps: float
    d2h_mean_ms: float
    d2h_min_ms: float
    d2h_p90_ms: float
    d2h_bw_mean_gbps: float
    d2h_bw_min_gbps: float


def parse_dtype(name: str) -> torch.dtype:
    name = name.lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def gbps(nbytes: int, ms: float) -> float:
    if ms <= 0:
        return float("inf")
    return nbytes / (ms / 1000.0) / (1024 ** 3)


def percentile(xs: list[float], p: float) -> float:
    assert xs
    xs = sorted(xs)
    idx = int(round((len(xs) - 1) * p))
    return xs[idx]


def summarize(times: list[float]) -> dict:
    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "p10": percentile(times, 0.10),
        "p90": percentile(times, 0.90),
    }


def cuda_event_time_ms(fn, warmup: int, repeat: int) -> list[float]:
    """
    Measure CUDA operations with CUDA events.

    Important:
        copy_(..., non_blocking=True) is asynchronous, so Python wall-clock
        timing is not reliable here. CUDA events measure GPU-visible elapsed time.
    """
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

    return times


def kv_nbytes(
    *,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> int:
    return (
        2
        * num_layers
        * num_blocks
        * block_size
        * num_kv_heads
        * head_dim
        * dtype_nbytes(dtype)
    )


def allocate_kv_tensors(
    *,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
):
    """
    Allocate one exact-size KV tensor for this prefix length.

    This is intentionally NOT:
        kv[:, :, :num_blocks]

    because slicing from a larger max_blocks tensor can create a strided
    non-contiguous view and pollute the bandwidth result.
    """
    kv_cpu = torch.empty(
        2,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device="cpu",
        pin_memory=True,
    )

    kv_gpu = torch.empty_like(kv_cpu, device="cuda")

    assert kv_cpu.is_pinned(), "CPU KV tensor must be pinned."
    assert kv_cpu.is_contiguous(), "CPU KV tensor should be contiguous."
    assert kv_gpu.is_contiguous(), "GPU KV tensor should be contiguous."

    return kv_cpu, kv_gpu


def bench_one_prefix(
    *,
    prefix_len: int,
    num_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    warmup: int,
    repeat: int,
) -> Result:
    num_blocks = math.ceil(prefix_len / block_size)
    nbytes = kv_nbytes(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )

    kv_cpu, kv_gpu = allocate_kv_tensors(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )

    # Touch memory once.
    kv_cpu.zero_()
    kv_gpu.zero_()
    torch.cuda.synchronize()

    def h2d_copy():
        kv_gpu.copy_(kv_cpu, non_blocking=True)

    def d2h_copy():
        kv_cpu.copy_(kv_gpu, non_blocking=True)

    h2d_times = cuda_event_time_ms(h2d_copy, warmup=warmup, repeat=repeat)
    d2h_times = cuda_event_time_ms(d2h_copy, warmup=warmup, repeat=repeat)

    h2d = summarize(h2d_times)
    d2h = summarize(d2h_times)

    result = Result(
        prefix_len=prefix_len,
        num_blocks=num_blocks,
        kv_mb=nbytes / 1024**2,
        h2d_mean_ms=h2d["mean"],
        h2d_min_ms=h2d["min"],
        h2d_p90_ms=h2d["p90"],
        h2d_bw_mean_gbps=gbps(nbytes, h2d["mean"]),
        h2d_bw_min_gbps=gbps(nbytes, h2d["min"]),
        d2h_mean_ms=d2h["mean"],
        d2h_min_ms=d2h["min"],
        d2h_p90_ms=d2h["p90"],
        d2h_bw_mean_gbps=gbps(nbytes, d2h["mean"]),
        d2h_bw_min_gbps=gbps(nbytes, d2h["min"]),
    )

    del kv_cpu, kv_gpu
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    return result


def print_header():
    print(
        f"{'prefix':>8} "
        f"{'blocks':>7} "
        f"{'kv_MB':>10} | "
        f"{'H2D_mean':>10} "
        f"{'H2D_min':>9} "
        f"{'H2D_p90':>9} "
        f"{'H2D_BW':>9} | "
        f"{'D2H_mean':>10} "
        f"{'D2H_min':>9} "
        f"{'D2H_p90':>9} "
        f"{'D2H_BW':>9}"
    )


def print_result(r: Result):
    print(
        f"{r.prefix_len:8d} "
        f"{r.num_blocks:7d} "
        f"{r.kv_mb:10.1f} | "
        f"{r.h2d_mean_ms:10.3f} "
        f"{r.h2d_min_ms:9.3f} "
        f"{r.h2d_p90_ms:9.3f} "
        f"{r.h2d_bw_mean_gbps:9.2f} | "
        f"{r.d2h_mean_ms:10.3f} "
        f"{r.d2h_min_ms:9.3f} "
        f"{r.d2h_p90_ms:9.3f} "
        f"{r.d2h_bw_mean_gbps:9.2f}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)

    # Qwen3-8B common values:
    #   num_layers = 36
    #   num_attention_heads = 32
    #   num_key_value_heads = 8
    #   head_dim = 128
    #
    # If TP=2, pass --num-kv-heads 4.
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--num-kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", type=str, default="bf16")

    parser.add_argument(
        "--prefix-lens",
        type=int,
        nargs="+",
        default=[256, 512, 1024, 2048, 4096, 8192, 12288, 16384],
    )

    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)

    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is not available."

    torch.cuda.set_device(args.device)
    dtype = parse_dtype(args.dtype)

    props = torch.cuda.get_device_properties(args.device)

    print("=" * 120)
    print("KV contiguous H2D / D2H copy benchmark")
    print(f"device          : cuda:{args.device}")
    print(f"gpu name        : {props.name}")
    print(f"gpu memory      : {props.total_memory / 1024**3:.2f} GB")
    print(f"dtype           : {args.dtype}")
    print(f"num_layers      : {args.num_layers}")
    print(f"num_kv_heads    : {args.num_kv_heads}")
    print(f"head_dim        : {args.head_dim}")
    print(f"block_size      : {args.block_size}")
    print(f"warmup / repeat : {args.warmup} / {args.repeat}")
    print("KV layout       : (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)")
    print("copy mode       : full contiguous tensor copy")
    print("=" * 120)

    print_header()

    results = []
    for prefix_len in args.prefix_lens:
        result = bench_one_prefix(
            prefix_len=prefix_len,
            num_layers=args.num_layers,
            block_size=args.block_size,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            dtype=dtype,
            warmup=args.warmup,
            repeat=args.repeat,
        )
        results.append(result)
        print_result(result)

    print("\nInterpretation:")
    print("  - If H2D/D2H bandwidth is close to raw PCIe bandwidth, KV tensor itself is fine.")
    print("  - If this is close to 25 GB/s but your previous KV sliced/slot-wise copy is slow,")
    print("    the bottleneck is likely non-contiguous slicing or slot-wise copy granularity.")
    print("  - This benchmark is an upper bound for your current KV shape, not the real BlockManager path.")


if __name__ == "__main__":
    main()