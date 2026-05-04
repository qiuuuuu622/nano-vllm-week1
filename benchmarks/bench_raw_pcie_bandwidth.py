# benchmarks/bench_raw_pcie_bandwidth.py
"""
Raw PCIe / host-device bandwidth benchmark.

Purpose:
    Measure the upper-bound bandwidth of contiguous memory transfer:

        H2D: CPU pinned memory -> GPU memory
        D2H: GPU memory -> CPU pinned memory
        D2D: GPU memory -> GPU memory

This benchmark does NOT test KV layout.
This benchmark does NOT test slot-wise KV copy.
This benchmark does NOT test model recomputation.

Use this first to answer:
    "On this machine, what is the best possible H2D/D2H bandwidth?"

Result:
H2D: ≈ 25.0 GB/s
D2H: ≈ 24.6 GB/s
D2D: ≈ 425 ~ 428 GB/s，大块时稳定    

"""

import argparse
import gc
import os
import statistics
import time

import torch


def parse_size_to_bytes(s: str) -> int:
    """
    Examples:
        64MB
        1GB
        1024
    """
    s = s.strip().upper()
    if s.endswith("GB"):
        return int(float(s[:-2]) * 1024**3)
    if s.endswith("G"):
        return int(float(s[:-1]) * 1024**3)
    if s.endswith("MB"):
        return int(float(s[:-2]) * 1024**2)
    if s.endswith("M"):
        return int(float(s[:-1]) * 1024**2)
    if s.endswith("KB"):
        return int(float(s[:-2]) * 1024)
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def bytes_to_mb(n: int) -> float:
    return n / 1024**2


def gbps(nbytes: int, ms: float) -> float:
    if ms <= 0:
        return float("inf")
    return nbytes / (ms / 1000.0) / 1024**3


def cuda_event_time_ms(fn, warmup: int, repeat: int) -> list[float]:
    """
    Measure CUDA work using CUDA events.

    This is better than time.time() for GPU-side async operations.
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


def summarize(times: list[float]) -> dict:
    times_sorted = sorted(times)

    def pct(p: float) -> float:
        if not times_sorted:
            return float("nan")
        idx = int(round((len(times_sorted) - 1) * p))
        return times_sorted[idx]

    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "p10": pct(0.10),
        "p90": pct(0.90),
    }


def print_result(name: str, nbytes: int, times: list[float]):
    s = summarize(times)
    print(
        f"{name:<8} "
        f"size={bytes_to_mb(nbytes):9.1f} MB | "
        f"mean={s['mean']:9.3f} ms | "
        f"median={s['median']:9.3f} ms | "
        f"min={s['min']:9.3f} ms | "
        f"p90={s['p90']:9.3f} ms | "
        f"BW(mean)={gbps(nbytes, s['mean']):8.2f} GB/s | "
        f"BW(min)={gbps(nbytes, s['min']):8.2f} GB/s"
    )


def bench_one_size(nbytes: int, warmup: int, repeat: int, do_d2d: bool):
    # uint8 makes requested bytes exactly equal to tensor.numel().
    cpu_pinned = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
    gpu_a = torch.empty(nbytes, dtype=torch.uint8, device="cuda")

    # Touch memory once to avoid first-touch effects.
    cpu_pinned.fill_(1)
    gpu_a.fill_(2)
    torch.cuda.synchronize()

    # H2D: CPU pinned -> GPU
    h2d_times = cuda_event_time_ms(
        lambda: gpu_a.copy_(cpu_pinned, non_blocking=True),
        warmup=warmup,
        repeat=repeat,
    )

    # D2H: GPU -> CPU pinned
    d2h_times = cuda_event_time_ms(
        lambda: cpu_pinned.copy_(gpu_a, non_blocking=True),
        warmup=warmup,
        repeat=repeat,
    )

    print_result("H2D", nbytes, h2d_times)
    print_result("D2H", nbytes, d2h_times)

    if do_d2d:
        gpu_b = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        gpu_b.fill_(3)
        torch.cuda.synchronize()

        d2d_times = cuda_event_time_ms(
            lambda: gpu_b.copy_(gpu_a, non_blocking=True),
            warmup=warmup,
            repeat=repeat,
        )
        print_result("D2D", nbytes, d2d_times)

        del gpu_b

    del cpu_pinned, gpu_a
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--sizes",
        type=str,
        nargs="+",
        default=["16MB", "32MB", "64MB", "128MB", "256MB", "512MB", "1GB", "2GB"],
        help="Transfer sizes, e.g. 64MB 256MB 1GB",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--no-d2d", action="store_true")
    parser.add_argument(
        "--set-blocking",
        action="store_true",
        help="Set CUDA_LAUNCH_BLOCKING=1. Usually do NOT enable this for bandwidth tests.",
    )
    args = parser.parse_args()

    if args.set_blocking:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    assert torch.cuda.is_available(), "CUDA is not available."

    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)

    print("=" * 100)
    print("Raw H2D / D2H / D2D bandwidth benchmark")
    print(f"device              : cuda:{args.device}")
    print(f"gpu name            : {props.name}")
    print(f"total memory        : {props.total_memory / 1024**3:.2f} GB")
    print(f"warmup / repeat     : {args.warmup} / {args.repeat}")
    print(f"pinned memory       : yes")
    print(f"timing              : CUDA events")
    print("=" * 100)

    for size_str in args.sizes:
        nbytes = parse_size_to_bytes(size_str)
        print("\n" + "-" * 100)
        print(f"Transfer size: {size_str} = {bytes_to_mb(nbytes):.1f} MB")
        print("-" * 100)
        bench_one_size(
            nbytes=nbytes,
            warmup=args.warmup,
            repeat=args.repeat,
            do_d2d=not args.no_d2d,
        )


if __name__ == "__main__":
    main()