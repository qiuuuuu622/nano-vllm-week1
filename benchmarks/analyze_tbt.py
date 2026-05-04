"""Compare TBT stability benchmark runs side by side."""
import argparse, json, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    rows = []
    for f in args.files:
        with open(f) as fh:
            r = json.load(fh)
        tag = r["config"].get("tag", f)
        batch = r["config"].get("max_num_batched_tokens")
        s = r["summary"]
        rows.append({
            "tag": tag,
            "batch": batch,
            "wall": s["wall_s"],
            "steps": s["total_steps"],
            "before_p50": s["online_tbt_before"]["p50_ms"],
            "before_p99": s["online_tbt_before"]["p99_ms"],
            "during_p50": s["online_tbt_during"]["p50_ms"],
            "during_p99": s["online_tbt_during"]["p99_ms"],
            "during_max": s["online_tbt_during"]["max_ms"],
            "after_p50":  s["online_tbt_after"]["p50_ms"],
        })

    # print
    hdr = f"{'tag':<20} {'batch':>6} {'wall':>6} {'steps':>6} " \
          f"{'bp50':>6} {'bp99':>6} {'dp50':>7} {'dp99':>7} {'dmax':>7} {'ap50':>6}"
    print(hdr)
    print("-" * len(hdr))
    def fmt(v, w=6, d=1):
        return f"{'-':>{w}}" if v is None else f"{v:>{w}.{d}f}"
    for r in rows:
        print(f"{r['tag']:<20} {r['batch']:>6} "
              f"{fmt(r['wall'])} {r['steps']:>6d} "
              f"{fmt(r['before_p50'])} {fmt(r['before_p99'])} "
              f"{fmt(r['during_p50'], 7)} {fmt(r['during_p99'], 7)} "
              f"{fmt(r['during_max'], 7)} {fmt(r['after_p50'])}")

    print("\n(during_max is the money column — it shows whether the")
    print(" intruder was able to stall online users. Lower = better.)")

if __name__ == "__main__":
    main()