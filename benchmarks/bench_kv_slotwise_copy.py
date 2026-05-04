# benchmarks/bench_kv_slotwise_copy.py
"""
KV slot-wise copy benchmark.

Purpose:
    Measure the real transfer cost of copying KV cache one block slot at a time,
    matching the current BlockManager swap path:

        H2D swap-in:
            kv_gpu[:, :, gpu_slot].copy_(kv_cpu[:, :, cpu_slot], non_blocking=True)

        D2H writeback:
            kv_cpu[:, :, cpu_slot].copy_(kv_gpu[:, :, gpu_slot], non_blocking=True)

This is the third-layer benchmark:

    Layer 1: raw contiguous bytes copy
    Layer 2: full contiguous KV tensor copy
    Layer 3: slot-wise KV block copy  <-- this file

KV layout:
    (2, num_layers, total_blocks, block_size, num_kv_heads, head_dim)

where:
    2 = K and V

Important:
    This benchmark intentionally tests kv[:, :, slot], which may be a strided
    non-contiguous view depending on layout. That is exactly what we want to know.
"""

import argparse
import gc
import math
import random
import statistics
from dataclasses import dataclass

import torch


@dataclass
class Result:
    prefix_len: int
    num_copy_blocks: int
    total_blocks: int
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

    slot_view_contiguous: bool
    one_slot_mb: float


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


def allocate_kv_pool(
    *,
    num_layers: int,
    total_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
):
    kv_cpu = torch.empty(
        2,
        num_layers,
        total_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device="cpu",
        pin_memory=True,
    )
    kv_gpu = torch.empty_like(kv_cpu, device="cuda")

    assert kv_cpu.is_pinned(), "CPU KV tensor must be pinned."
    assert kv_cpu.is_contiguous(), "Full CPU KV pool should be contiguous."
    assert kv_gpu.is_contiguous(), "Full GPU KV pool should be contiguous."

    return kv_cpu, kv_gpu


def build_slot_pairs(
    *,
    total_blocks: int,
    num_copy_blocks: int,
    mode: str,
    seed: int,
) -> list[tuple[int, int]]:
    """
    Returns pairs:
        (cpu_slot, gpu_slot)

    mode:
        sequential:
            copy slot 0..num_copy_blocks-1

        random:
            copy random source/destination slots.
            This is closer to a real cache after eviction/reuse, where CPU/GPU
            slots may not have the same ids and may be scattered.
    """
    if num_copy_blocks > total_blocks:
        raise ValueError(
            f"num_copy_blocks={num_copy_blocks} cannot exceed total_blocks={total_blocks}"
        )

    if mode == "sequential":
        return [(i, i) for i in range(num_copy_blocks)]

    if mode == "random":
        rng = random.Random(seed)
        cpu_slots = list(range(total_blocks))
        gpu_slots = list(range(total_blocks))
        rng.shuffle(cpu_slots)
        rng.shuffle(gpu_slots)
        return list(zip(cpu_slots[:num_copy_blocks], gpu_slots[:num_copy_blocks]))

    raise ValueError(f"Unsupported slot mode: {mode}")


def bench_one_prefix(
    *,
    prefix_len: int,
    total_blocks: int,
    num_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    warmup: int,
    repeat: int,
    slot_mode: str,
    seed: int,
    per_copy_event: bool,
) -> Result:
    num_copy_blocks = math.ceil(prefix_len / block_size)
    if total_blocks < num_copy_blocks:
        total_blocks = num_copy_blocks

    nbytes = kv_nbytes(
        num_layers=num_layers,
        num_blocks=num_copy_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )

    one_slot_bytes = kv_nbytes(
        num_layers=num_layers,
        num_blocks=1,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )

    kv_cpu, kv_gpu = allocate_kv_pool(
        num_layers=num_layers,
        total_blocks=total_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )

    # Touch memory once.
    kv_cpu.zero_()
    kv_gpu.zero_()
    torch.cuda.synchronize()

    slot_pairs = build_slot_pairs(
        total_blocks=total_blocks,
        num_copy_blocks=num_copy_blocks,
        mode=slot_mode,
        seed=seed,
    )

    # Inspect whether the real slot view is contiguous.
    slot_view_contiguous = kv_gpu[:, :, 0].is_contiguous()

    def h2d_slotwise():
        # Simulate BlockManager H2D swap-in:
        #   GPU slot receives data from CPU slot.
        for cpu_slot, gpu_slot in slot_pairs:
            kv_gpu[:, :, gpu_slot].copy_(
                kv_cpu[:, :, cpu_slot],
                non_blocking=True,
            )

    def d2h_slotwise():
        # Simulate BlockManager D2H writeback:
        #   CPU slot receives data from GPU slot.
        for cpu_slot, gpu_slot in slot_pairs:
            kv_cpu[:, :, cpu_slot].copy_(
                kv_gpu[:, :, gpu_slot],
                non_blocking=True,
            )

    def h2d_slotwise_with_event_per_copy():
        # Optional stress test:
        # this is NOT recommended in real implementation, but helps quantify
        # the overhead if every block copy records its own event.
        for cpu_slot, gpu_slot in slot_pairs:
            kv_gpu[:, :, gpu_slot].copy_(
                kv_cpu[:, :, cpu_slot],
                non_blocking=True,
            )
            evt = torch.cuda.Event()
            evt.record()

    def d2h_slotwise_with_event_per_copy():
        for cpu_slot, gpu_slot in slot_pairs:
            kv_cpu[:, :, cpu_slot].copy_(
                kv_gpu[:, :, gpu_slot],
                non_blocking=True,
            )
            evt = torch.cuda.Event()
            evt.record()

    h2d_fn = h2d_slotwise_with_event_per_copy if per_copy_event else h2d_slotwise
    d2h_fn = d2h_slotwise_with_event_per_copy if per_copy_event else d2h_slotwise

    h2d_times = cuda_event_time_ms(h2d_fn, warmup=warmup, repeat=repeat)
    d2h_times = cuda_event_time_ms(d2h_fn, warmup=warmup, repeat=repeat)

    h2d = summarize(h2d_times)
    d2h = summarize(d2h_times)

    result = Result(
        prefix_len=prefix_len,
        num_copy_blocks=num_copy_blocks,
        total_blocks=total_blocks,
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

        slot_view_contiguous=slot_view_contiguous,
        one_slot_mb=one_slot_bytes / 1024**2,
    )

    del kv_cpu, kv_gpu
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    return result


def print_header():
    print(
        f"{'prefix':>8} "
        f"{'copy_blk':>8} "
        f"{'total_blk':>9} "
        f"{'kv_MB':>10} "
        f"{'1blk_MB':>9} "
        f"{'contig?':>8} | "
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
        f"{r.num_copy_blocks:8d} "
        f"{r.total_blocks:9d} "
        f"{r.kv_mb:10.1f} "
        f"{r.one_slot_mb:9.1f} "
        f"{str(r.slot_view_contiguous):>8} | "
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

    parser.add_argument(
        "--total-blocks",
        type=int,
        default=128,
        help=(
            "Total slots in the KV pool. Should be >= max(prefix_len/block_size). "
            "Use a larger value to mimic a real KV pool with many blocks."
        ),
    )

    parser.add_argument(
        "--slot-mode",
        type=str,
        default="sequential",
        choices=["sequential", "random"],
        help=(
            "sequential: cpu_slot == gpu_slot == 0..N-1. "
            "random: scattered cpu/gpu slots, closer to real eviction/reuse."
        ),
    )

    parser.add_argument(
        "--per-copy-event",
        action="store_true",
        help=(
            "Record one CUDA event after each block copy. This is not the normal "
            "recommended path, but helps estimate event overhead if implemented poorly."
        ),
    )

    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)

    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is not available."

    torch.cuda.set_device(args.device)
    dtype = parse_dtype(args.dtype)

    props = torch.cuda.get_device_properties(args.device)

    max_needed_blocks = max(math.ceil(x / args.block_size) for x in args.prefix_lens)
    if args.total_blocks < max_needed_blocks:
        print(
            f"[warn] --total-blocks {args.total_blocks} < max needed {max_needed_blocks}; "
            f"will internally enlarge per case."
        )

    print("=" * 140)
    print("KV slot-wise H2D / D2H copy benchmark")
    print(f"device           : cuda:{args.device}")
    print(f"gpu name         : {props.name}")
    print(f"gpu memory       : {props.total_memory / 1024**3:.2f} GB")
    print(f"dtype            : {args.dtype}")
    print(f"num_layers       : {args.num_layers}")
    print(f"num_kv_heads     : {args.num_kv_heads}")
    print(f"head_dim         : {args.head_dim}")
    print(f"block_size       : {args.block_size}")
    print(f"total_blocks     : {args.total_blocks}")
    print(f"slot_mode        : {args.slot_mode}")
    print(f"per_copy_event   : {args.per_copy_event}")
    print(f"warmup / repeat  : {args.warmup} / {args.repeat}")
    print("KV layout        : (2, num_layers, total_blocks, block_size, num_kv_heads, head_dim)")
    print("copy mode        : slot-wise kv[:, :, slot].copy_(...)")
    print("=" * 140)

    print_header()

    results: list[Result] = []

    for prefix_len in args.prefix_lens:
        r = bench_one_prefix(
            prefix_len=prefix_len,
            total_blocks=args.total_blocks,
            num_layers=args.num_layers,
            block_size=args.block_size,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            dtype=dtype,
            warmup=args.warmup,
            repeat=args.repeat,
            slot_mode=args.slot_mode,
            seed=args.seed,
            per_copy_event=args.per_copy_event,
        )
        results.append(r)
        print_result(r)

    print("\nInterpretation:")
    print("  - Compare H2D_BW/D2H_BW here with raw copy and KV contiguous copy.")
    print("  - If this is much lower than ~25 GB/s, the real BlockManager slot-wise path is inefficient.")
    print("  - If slot_view_contiguous is False, kv[:, :, slot] is a strided view under the current layout.")
    print("  - sequential mode tests ideal slot ids; random mode is closer to real cache eviction/reuse.")
    print("  - Do not use per-copy-event for the normal path unless you intentionally want one event per block.")


if __name__ == "__main__":
    main()