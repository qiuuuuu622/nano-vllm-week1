# benchmarks/bench_kv_runbased_copy.py
"""
Run-based layer-wise contiguous KV copy benchmark.

Purpose:
    Measure the transfer cost when we batch slot-wise BlockManager swaps into
    larger contiguous copies, instead of issuing one strided copy per block.

    This is the proposed optimization for the layer-3 slowdown observed in
    bench_kv_slotwise_copy.py: H2D ~4-5 GB/s and D2H ~1 GB/s caused by every
    `kv[:, :, slot].copy_()` being internally split into 2*L small cudaMemcpys.

KV layout (unchanged):
    (2, num_layers, total_blocks, block_size, num_kv_heads, head_dim)

    With (kv_idx, layer_idx) fixed, the trailing dims
        (total_blocks, block_size, num_kv_heads, head_dim)
    are contiguous. So a slice over a contiguous slot range
        kv[kv_idx, layer_idx, b_lo:b_hi]
    is a single contiguous chunk and copies in ONE memcpy, not 2*L of them.

Strategies under test:

    naive_slotwise:
        Baseline. One copy_ per (cpu_slot, gpu_slot) pair, exactly like
        the current BlockManager._schedule_swap_in / _schedule_writeback.
        For each pair: 2*L small cudaMemcpys.
        Cost ~ num_pairs * 2 * L * launch_overhead.

    runbased:
        Group pairs into runs where BOTH cpu_slot and gpu_slot are consecutive
        and aligned. For each run, loop over (kv_idx, layer_idx) and issue
        ONE contiguous copy_ over the slot range. Falls back to naive for
        run length 1.
        Cost ~ num_runs * 2 * L * launch_overhead.

    indexed:
        For scattered slots that can't form runs, gather GPU side into a
        contiguous staging tensor with index_select (one kernel per layer),
        then a single contiguous copy to/from CPU at known dst slots.
        Used to cover the worst case where slot ids are completely random.
        Cost ~ 2 * L * launch_overhead + extra gather/scatter kernel time.

Slot patterns:

    sequential:
        cpu_slot == gpu_slot == 0..N-1. One big run. Best case for runbased.

    runs:
        Several medium-length runs (configurable). Realistic case after
        a batch of evictions+swap-ins where the BlockManager allocated
        consecutive free slots.

    scattered:
        Random cpu and gpu slot ids. Worst case for runbased (degenerates
        to naive). Indexed strategy should win here.
"""

import argparse
import gc
import math
import random
import statistics
from dataclasses import dataclass, field

import torch


@dataclass
class Result:
    strategy: str
    pattern: str
    prefix_len: int
    num_pairs: int
    num_runs: int
    avg_run_len: float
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


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------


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


def kv_nbytes(*, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype):
    return (
        2 * num_layers * num_blocks * block_size * num_kv_heads * head_dim
        * dtype_nbytes(dtype)
    )


# ---------------------------------------------------------------------------
# pool + slot pair construction
# ---------------------------------------------------------------------------


def allocate_kv_pool(*, num_layers, total_blocks, block_size, num_kv_heads, head_dim, dtype):
    kv_cpu = torch.empty(
        2, num_layers, total_blocks, block_size, num_kv_heads, head_dim,
        dtype=dtype, device="cpu", pin_memory=True,
    )
    kv_gpu = torch.empty_like(kv_cpu, device="cuda")
    assert kv_cpu.is_pinned()
    assert kv_cpu.is_contiguous()
    assert kv_gpu.is_contiguous()
    return kv_cpu, kv_gpu


def build_slot_pairs(
    *,
    total_blocks: int,
    num_pairs: int,
    pattern: str,
    target_run_len: int,
    seed: int,
) -> list[tuple[int, int]]:
    """
    Returns a list of (cpu_slot, gpu_slot) pairs.

    pattern:
        sequential : cpu_slot == gpu_slot == i. One big run.
        runs       : several runs of length ~target_run_len, both sides
                     consecutive within each run.
        scattered  : independently shuffled cpu_slot and gpu_slot.
                     Run length is essentially 1.
    """
    if num_pairs > total_blocks:
        raise ValueError(f"num_pairs={num_pairs} > total_blocks={total_blocks}")

    rng = random.Random(seed)

    if pattern == "sequential":
        return [(i, i) for i in range(num_pairs)]

    if pattern == "runs":
        # Build runs of length target_run_len. For each run, pick
        # disjoint base offsets on CPU and GPU sides such that within
        # the run both sides advance by 1.
        run_len = max(1, target_run_len)
        num_runs = math.ceil(num_pairs / run_len)

        # Generate non-overlapping base offsets on each side.
        def pick_bases(n_runs, run_len, total):
            slots_needed = n_runs * run_len
            if slots_needed > total:
                raise ValueError(
                    f"need {slots_needed} slots for {n_runs} runs of {run_len}, "
                    f"but only {total} available"
                )
            # Lay out evenly spaced base offsets, then jitter to look realistic.
            stride = total // n_runs
            bases = [i * stride for i in range(n_runs)]
            rng.shuffle(bases)
            # Make sure no run overruns total_blocks.
            for b in bases:
                assert b + run_len <= total
            return bases

        cpu_bases = pick_bases(num_runs, run_len, total_blocks)
        gpu_bases = pick_bases(num_runs, run_len, total_blocks)

        pairs = []
        produced = 0
        for cb, gb in zip(cpu_bases, gpu_bases):
            for k in range(run_len):
                if produced >= num_pairs:
                    break
                pairs.append((cb + k, gb + k))
                produced += 1
        return pairs

    if pattern == "scattered":
        cpu_slots = list(range(total_blocks))
        gpu_slots = list(range(total_blocks))
        rng.shuffle(cpu_slots)
        rng.shuffle(gpu_slots)
        return list(zip(cpu_slots[:num_pairs], gpu_slots[:num_pairs]))

    raise ValueError(f"Unsupported pattern: {pattern}")


def detect_runs(pairs: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """
    Group pairs into runs where BOTH cpu_slot and gpu_slot increase by 1.
    Returns a list of (cpu_start, gpu_start, length).
    Order of pairs is preserved as given (caller can pre-sort if desired).
    """
    if not pairs:
        return []
    runs = []
    cs, gs = pairs[0]
    length = 1
    for i in range(1, len(pairs)):
        c, g = pairs[i]
        if c == cs + length and g == gs + length:
            length += 1
        else:
            runs.append((cs, gs, length))
            cs, gs = c, g
            length = 1
    runs.append((cs, gs, length))
    return runs


# ---------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------


def make_h2d_naive(kv_gpu, kv_cpu, pairs):
    def fn():
        for cpu_slot, gpu_slot in pairs:
            kv_gpu[:, :, gpu_slot].copy_(
                kv_cpu[:, :, cpu_slot], non_blocking=True
            )
    return fn


def make_d2h_naive(kv_gpu, kv_cpu, pairs):
    def fn():
        for cpu_slot, gpu_slot in pairs:
            kv_cpu[:, :, cpu_slot].copy_(
                kv_gpu[:, :, gpu_slot], non_blocking=True
            )
    return fn


def make_h2d_runbased(kv_gpu, kv_cpu, pairs):
    """
    For each run (cs, gs, length), and each (kv, layer), copy a contiguous
    slot range in one shot:
        kv_gpu[kv, layer, gs:gs+length] <- kv_cpu[kv, layer, cs:cs+length]

    Note: we hoist the run loop OUTSIDE the (kv, layer) loop so the launch
    pattern is num_runs * 2 * L copies. If num_runs=1, that is the absolute
    minimum 2*L launches independent of how many blocks are in the run.
    """
    runs = detect_runs(pairs)
    L = kv_gpu.shape[1]

    def fn():
        for cs, gs, length in runs:
            for kv_idx in range(2):
                for layer_idx in range(L):
                    kv_gpu[kv_idx, layer_idx, gs:gs + length].copy_(
                        kv_cpu[kv_idx, layer_idx, cs:cs + length],
                        non_blocking=True,
                    )
    return fn


def make_d2h_runbased(kv_gpu, kv_cpu, pairs):
    runs = detect_runs(pairs)
    L = kv_gpu.shape[1]

    def fn():
        for cs, gs, length in runs:
            for kv_idx in range(2):
                for layer_idx in range(L):
                    kv_cpu[kv_idx, layer_idx, cs:cs + length].copy_(
                        kv_gpu[kv_idx, layer_idx, gs:gs + length],
                        non_blocking=True,
                    )
    return fn


def make_h2d_indexed(kv_gpu, kv_cpu, pairs):
    """
    Scattered-slot strategy:
        1. Build a contiguous CPU staging tensor by gathering kv_cpu along
           the slot axis with cpu_slot indices. CPU gather is cheap because
           the tensor is in pinned RAM and gather is just a memcpy per slot,
           but it produces a fully contiguous tensor.
        2. Single big H2D copy_ from staging into a contiguous GPU staging.
        3. Scatter on GPU into final gpu_slot positions with index_copy_.

    For benchmarking, we pre-build the index tensors so per-iter work
    only includes the actual gather + memcpy + scatter.

    Important: this uses extra memory (one staging copy on each side).
    Whether it beats runbased depends on how scattered the pattern is.
    """
    cpu_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cpu")
    gpu_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device="cuda")

    # GPU staging holds the gathered & transferred blocks contiguously.
    # Shape: (2, L, num_pairs, block_size, num_kv_heads, head_dim).
    n = len(pairs)
    staging_gpu = torch.empty(
        2, kv_gpu.shape[1], n, *kv_gpu.shape[3:],
        dtype=kv_gpu.dtype, device="cuda",
    )
    staging_cpu = torch.empty_like(staging_gpu, device="cpu", pin_memory=True)

    def fn():
        # 1. CPU-side gather: kv_cpu[:, :, cpu_idx] -> staging_cpu
        torch.index_select(kv_cpu, dim=2, index=cpu_idx, out=staging_cpu)
        # 2. Single contiguous H2D
        staging_gpu.copy_(staging_cpu, non_blocking=True)
        # 3. GPU-side scatter into final positions
        # kv_gpu[:, :, gpu_idx] = staging_gpu, but we need index_copy_ per (kv, L).
        # Equivalent broadcast via index_copy_ on dim=2 of the 6D tensor:
        kv_gpu.index_copy_(2, gpu_idx, staging_gpu)
    return fn


def make_d2h_indexed(kv_gpu, kv_cpu, pairs):
    cpu_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cpu")
    gpu_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device="cuda")

    n = len(pairs)
    staging_gpu = torch.empty(
        2, kv_gpu.shape[1], n, *kv_gpu.shape[3:],
        dtype=kv_gpu.dtype, device="cuda",
    )
    staging_cpu = torch.empty_like(staging_gpu, device="cpu", pin_memory=True)

    def fn():
        # 1. GPU-side gather into contiguous staging
        torch.index_select(kv_gpu, dim=2, index=gpu_idx, out=staging_gpu)
        # 2. Single contiguous D2H
        staging_cpu.copy_(staging_gpu, non_blocking=True)
        # 3. CPU-side scatter
        kv_cpu.index_copy_(2, cpu_idx, staging_cpu)
    return fn


STRATEGIES = {
    "naive_slotwise": (make_h2d_naive, make_d2h_naive),
    "runbased": (make_h2d_runbased, make_d2h_runbased),
    "indexed": (make_h2d_indexed, make_d2h_indexed),
}


# ---------------------------------------------------------------------------
# benchmark driver
# ---------------------------------------------------------------------------


def bench_one(
    *,
    strategy: str,
    pattern: str,
    prefix_len: int,
    total_blocks: int,
    num_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    target_run_len: int,
    warmup: int,
    repeat: int,
    seed: int,
) -> Result:
    num_pairs = math.ceil(prefix_len / block_size)
    if total_blocks < num_pairs:
        total_blocks = num_pairs

    nbytes = kv_nbytes(
        num_layers=num_layers,
        num_blocks=num_pairs,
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
    kv_cpu.zero_()
    kv_gpu.zero_()
    torch.cuda.synchronize()

    pairs = build_slot_pairs(
        total_blocks=total_blocks,
        num_pairs=num_pairs,
        pattern=pattern,
        target_run_len=target_run_len,
        seed=seed,
    )
    runs = detect_runs(pairs)
    avg_run_len = len(pairs) / max(1, len(runs))

    h2d_factory, d2h_factory = STRATEGIES[strategy]
    h2d_fn = h2d_factory(kv_gpu, kv_cpu, pairs)
    d2h_fn = d2h_factory(kv_gpu, kv_cpu, pairs)

    h2d_times = cuda_event_time_ms(h2d_fn, warmup=warmup, repeat=repeat)
    d2h_times = cuda_event_time_ms(d2h_fn, warmup=warmup, repeat=repeat)

    h2d = summarize(h2d_times)
    d2h = summarize(d2h_times)

    result = Result(
        strategy=strategy,
        pattern=pattern,
        prefix_len=prefix_len,
        num_pairs=num_pairs,
        num_runs=len(runs),
        avg_run_len=avg_run_len,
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
        f"{'strategy':>15} "
        f"{'pattern':>11} "
        f"{'prefix':>7} "
        f"{'pairs':>6} "
        f"{'runs':>5} "
        f"{'avg_run':>8} "
        f"{'kv_MB':>9} | "
        f"{'H2D_mean':>9} "
        f"{'H2D_min':>8} "
        f"{'H2D_BW':>8} | "
        f"{'D2H_mean':>9} "
        f"{'D2H_min':>8} "
        f"{'D2H_BW':>8}"
    )


def print_result(r: Result):
    print(
        f"{r.strategy:>15} "
        f"{r.pattern:>11} "
        f"{r.prefix_len:7d} "
        f"{r.num_pairs:6d} "
        f"{r.num_runs:5d} "
        f"{r.avg_run_len:8.2f} "
        f"{r.kv_mb:9.1f} | "
        f"{r.h2d_mean_ms:9.3f} "
        f"{r.h2d_min_ms:8.3f} "
        f"{r.h2d_bw_mean_gbps:8.2f} | "
        f"{r.d2h_mean_ms:9.3f} "
        f"{r.d2h_min_ms:8.3f} "
        f"{r.d2h_bw_mean_gbps:8.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)

    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--num-kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", type=str, default="bf16")

    parser.add_argument(
        "--prefix-lens", type=int, nargs="+",
        default=[256, 512, 1024, 2048, 4096, 8192, 12288, 16384],
    )
    parser.add_argument("--total-blocks", type=int, default=512)

    parser.add_argument(
        "--strategies", type=str, nargs="+",
        default=["naive_slotwise", "runbased", "indexed"],
        choices=list(STRATEGIES.keys()),
    )
    parser.add_argument(
        "--patterns", type=str, nargs="+",
        default=["sequential", "runs", "scattered"],
        choices=["sequential", "runs", "scattered"],
    )
    parser.add_argument(
        "--target-run-len", type=int, default=4,
        help="For pattern=runs, the desired length of each run.",
    )

    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)

    args = parser.parse_args()

    assert torch.cuda.is_available()
    torch.cuda.set_device(args.device)
    dtype = parse_dtype(args.dtype)
    props = torch.cuda.get_device_properties(args.device)

    print("=" * 130)
    print("Run-based layer-wise KV copy benchmark")
    print(f"device           : cuda:{args.device}  ({props.name})")
    print(f"dtype            : {args.dtype}")
    print(f"num_layers       : {args.num_layers}")
    print(f"num_kv_heads     : {args.num_kv_heads}")
    print(f"head_dim         : {args.head_dim}")
    print(f"block_size       : {args.block_size}")
    print(f"total_blocks     : {args.total_blocks}")
    print(f"target_run_len   : {args.target_run_len}  (only used for pattern=runs)")
    print(f"strategies       : {args.strategies}")
    print(f"patterns         : {args.patterns}")
    print(f"warmup / repeat  : {args.warmup} / {args.repeat}")
    print("KV layout        : (2, num_layers, total_blocks, block_size, num_kv_heads, head_dim)")
    print("=" * 130)

    print_header()

    results: list[Result] = []
    for pattern in args.patterns:
        for prefix_len in args.prefix_lens:
            for strategy in args.strategies:
                r = bench_one(
                    strategy=strategy,
                    pattern=pattern,
                    prefix_len=prefix_len,
                    total_blocks=args.total_blocks,
                    num_layers=args.num_layers,
                    block_size=args.block_size,
                    num_kv_heads=args.num_kv_heads,
                    head_dim=args.head_dim,
                    dtype=dtype,
                    target_run_len=args.target_run_len,
                    warmup=args.warmup,
                    repeat=args.repeat,
                    seed=args.seed,
                )
                results.append(r)
                print_result(r)
        # blank line between patterns for readability
        print()

    print("Interpretation:")
    print("  - sequential pattern: runbased should approach raw PCIe (~25 GB/s on PCIe4 x16).")
    print("  - runs pattern:       runbased BW depends on avg_run_len; longer runs = more amortization.")
    print("  - scattered pattern:  runbased degenerates to naive (avg_run=1). indexed should win here")
    print("                        IF index_select+single contiguous H2D beats N tiny strided copies.")
    print("  - Compare H2D_BW and D2H_BW columns directly: D2H gap should shrink the most after batching")
    print("    (the original 1 GB/s D2H was dominated by per-copy launch overhead).")


if __name__ == "__main__":
    main()