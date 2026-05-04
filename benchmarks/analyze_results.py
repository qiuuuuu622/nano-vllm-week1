"""Analyze benchmark JSON outputs and produce a baseline report.

Reads any of the JSON files written by benchmark_rag / multi_turn / burst
and produces:
  * a summary text table
  * TTFT/latency CDF plot
  * hit-rate-over-time plot (for rag + multi_turn)
  * GPU memory trace plot

Usage:
  python -m benchmarks.analyze_results results/rag_baseline.json
  python -m benchmarks.analyze_results results/*.json
"""

import argparse
import json
import os
from glob import glob

import numpy as np


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def percentiles(xs, ps=(50, 90, 95, 99)):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {f"p{p}": None for p in ps}
    arr = np.array(xs)
    return {f"p{p}": float(np.percentile(arr, p)) for p in ps}


def summarize(path: str, data: dict) -> dict:
    cfg = data["config"]
    fs = data["final_stats"]
    reqs = data["per_request"]
    ttfts = [r.get("ttft_s") for r in reqs]
    lats = [r.get("latency_s") for r in reqs]
    row = {
        "file": os.path.basename(path),
        "tag": cfg.get("tag", "?"),
        "num_requests": len(reqs),
        "wall_s": round(data["wall_time_s"], 1),
        "hit_rate": round(fs["cache_hit_rate"], 4),
        "gpu_hit_rate": round(fs.get("gpu_hit_rate", 0.0), 4),
        "cpu_hit_rate": round(fs.get("cpu_hit_rate", 0.0), 4),
        "cpu_hits": fs.get("cpu_cache_hits", 0),
        "evictions": fs["blocks_evicted"],
        "gpu_evict": fs.get("gpu_evictions", 0),
        "cpu_evict": fs.get("cpu_evictions", 0),
        "preemptions": fs["preemptions"],
        "h2d_blk": fs.get("h2d_blocks", 0),
        "h2d_gb": round(fs.get("h2d_gb", 0.0), 2),
        "h2d_time_s": round(fs.get("h2d_copy_time_s", 0.0), 2),
        "h2d_gbps": round(fs.get("h2d_effective_gbps", 0.0), 2),
        "d2h_blk": fs.get("d2h_blocks", 0),
        "d2h_gb": round(fs.get("d2h_gb", 0.0), 2),
        "d2h_time_s": round(fs.get("d2h_copy_time_s", 0.0), 2),
        "d2h_gbps": round(fs.get("d2h_effective_gbps", 0.0), 2),
        "swap_wait_s": round(fs.get("swap_wait_time_s", 0.0), 4),
        "swap_wait_events": fs.get("swap_wait_events", 0),
        "pending_copies": fs.get("pending_copy_records", 0),
        "prefill_time_s": round(fs["prefill_time_s"], 2),
        "decode_time_s": round(fs["decode_time_s"], 2),
        "prefill_tokens_computed": fs["prefill_tokens_computed"],
        "decode_tokens_generated": fs["decode_tokens_generated"],
        **{f"ttft_{k}": v for k, v in percentiles(ttfts).items()},
        **{f"lat_{k}": v for k, v in percentiles(lats).items()},
    }
    return row


def print_table(rows: list[dict]):
    if not rows:
        print("no data")
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(str(c)), max(len(str(r[c])) for r in rows)) for c in cols}
    header = "  ".join(f"{c:<{widths[c]}}" for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(f"{str(r[c]):<{widths[c]}}" for c in cols))


def try_plot(rows_with_data: list[tuple[str, dict]], outdir: str):
    """Generate plots. Gracefully skip if matplotlib unavailable."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[analyze] matplotlib not installed; skipping plots")
        return
    os.makedirs(outdir, exist_ok=True)

    # --- TTFT CDF -----------------------------------------------------------
    plt.figure(figsize=(7, 4))
    for path, data in rows_with_data:
        ts = sorted(r["ttft_s"] for r in data["per_request"] if r.get("ttft_s"))
        if not ts:
            continue
        y = np.linspace(0, 1, len(ts))
        label = os.path.basename(path).replace(".json", "")
        plt.plot(ts, y, label=label)
    plt.xlabel("TTFT (s)")
    plt.ylabel("CDF")
    plt.title("TTFT CDF across runs")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(outdir, "ttft_cdf.png")
    plt.savefig(p, dpi=120)
    plt.close()
    print(f"[analyze] wrote {p}")

    # --- Cache hit rate over time (uses running_stats if present) ----------
    plt.figure(figsize=(7, 4))
    any_plot = False
    for path, data in rows_with_data:
        xs, ys = [], []
        for r in data["per_request"]:
            s = r.get("running_stats") or {}
            if "cache_hit_rate" in s:
                xs.append(r["request_index"] if "request_index" in r else len(xs))
                ys.append(s["cache_hit_rate"])
            elif "running_hit_rate" in r:
                xs.append(len(xs))
                ys.append(r["running_hit_rate"])
        if xs:
            any_plot = True
            label = os.path.basename(path).replace(".json", "")
            plt.plot(xs, ys, label=label, alpha=0.85)
    if any_plot:
        plt.xlabel("Request #")
        plt.ylabel("Aggregate cache hit rate")
        plt.title("Cache hit rate over time")
        plt.ylim(0, 1)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        p = os.path.join(outdir, "hit_rate_over_time.png")
        plt.savefig(p, dpi=120)
        plt.close()
        print(f"[analyze] wrote {p}")
    else:
        plt.close()

    # --- Memory trace -------------------------------------------------------
    plt.figure(figsize=(7, 4))
    for path, data in rows_with_data:
        trace = data.get("memory_trace") or []
        if not trace:
            continue
        t0 = trace[0]["t"]
        xs = [s["t"] - t0 for s in trace]
        ys = [s["allocated_bytes"] / (1024 ** 3) for s in trace]  # GB
        label = os.path.basename(path).replace(".json", "")
        plt.plot(xs, ys, label=label, linewidth=0.8)
    plt.xlabel("Wall time (s)")
    plt.ylabel("GPU allocated (GB)")
    plt.title("GPU memory over time")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(outdir, "memory_trace.png")
    plt.savefig(p, dpi=120)
    plt.close()
    print(f"[analyze] wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--plot-dir", default="results/plots")
    args = ap.parse_args()

    # expand globs (some shells don't do it)
    files = []
    for p in args.paths:
        files.extend(sorted(glob(p)) or [p])

    rows = []
    paired = []
    for path in files:
        data = load(path)
        rows.append(summarize(path, data))
        paired.append((path, data))

    print_table(rows)
    try_plot(paired, args.plot_dir)


if __name__ == "__main__":
    main()
