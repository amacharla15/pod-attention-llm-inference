import glob, json, os, sys
import statistics as st

d = sys.argv[1]
keys = ["output_throughput", "mean_tpot_ms", "median_tpot_ms", "mean_ttft_ms", "median_ttft_ms", "mean_e2el_ms"]
runs = {}
for f in sorted(glob.glob(os.path.join(d, "r*_m*.json"))):
    mode = os.path.basename(f).split("_m")[1].split(".")[0]
    runs.setdefault(mode, []).append(json.load(open(f)))

print(d)
base = runs.get("0")
for k in keys:
    line = f"{k:18s}"
    for mode in sorted(runs):
        vals = [r[k] for r in runs[mode] if r.get(k) is not None]
        if not vals:
            continue
        m = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        line += f"  mode{mode}: {m:9.2f} +- {sd:6.2f}"
        if base and mode != "0":
            b = st.mean(r[k] for r in base)
            line += f" ({100 * (m - b) / b:+.2f}%)"
    print(line)
