# fits the decode / prefill attention time model used by the plugin, from the H100 microbenchmark logs in data/,
# then checks the dispatch rule against every measured config (POD vs FA3 varlen)
import glob, math, re

def parse(text):
    rows, cur = [], None
    for line in text.splitlines():
        m = re.search(r"chunk (\d+)(?: num_prefills (\d+))? prefill_ctx (\d+) decode_bs (\d+) decode_ctx (\d+)", line)
        if m:
            cur = dict(chunk=int(m[1]), npf=int(m[2] or 1), pctx=int(m[3]), bs=int(m[4]), ctx=int(m[5]))
        elif cur and "t_prefill=" in line:
            for k, v in re.findall(r"(\w+)=([\d.]+)", line):
                cur[k] = float(v)
            rows.append(cur)
            cur = None
    return rows

data = []
for f in sorted(glob.glob("data/*.txt")):
    for i, part in enumerate(re.split(r"python mixed_bench\S*\.py", open(f).read())):
        for r in parse(part):
            r["src"] = f"{f}#{i}"
            data.append(r)
print("configs:", len(data))
for r in data:
    r["wd"] = r["bs"] * r["ctx"]
    r["wp"] = r["npf"] * r["chunk"] * (r["pctx"] - r["chunk"] / 2)

def linfit(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return a, my - a * mx

fa = [r for r in data if "t_prefill_fa" in r]
a, b = linfit([r["wd"] for r in fa], [r["t_decode_fa"] for r in fa])
c, e = linfit([r["wp"] for r in fa], [r["t_prefill_fa"] for r in fa])
print(f"TD_A, TD_B = {a:.4e}, {b:.2f}")
print(f"TP_A, TP_B = {c:.4e}, {e:.2f}")

srcs = sorted(set(r["src"].split("#")[0] for r in data))
for ratio_min, ratio_max, wd_min in [(2.5, 1e9, 65536), (2.5, 20, 65536)]:
    print(f"rule: {ratio_min} <= ratio <= {ratio_max:g}, min decode kv {wd_min}")
    for s in srcs + ["all"]:
        rows = data if s == "all" else [r for r in data if r["src"].startswith(s)]
        pick = lambda r: ratio_min <= (a * r["wd"] + b) / (c * r["wp"] + e) <= ratio_max and r["wd"] >= wd_min
        fired = [r for r in rows if pick(r)]
        wrong = sum(1 for r in fired if r["E_pod"] > r["G_fa_varlen"])
        worst = max((r["E_pod"] / r["G_fa_varlen"] for r in fired), default=0)
        tot = sum(r["E_pod"] if pick(r) else r["G_fa_varlen"] for r in rows) / sum(r["G_fa_varlen"] for r in rows)
        print(f"  {s.split('/')[-1]}: picks POD in {len(fired)}/{len(rows)}, POD slower in {wrong}, "
              f"worst {worst:.3f}, total attention time vs always-FA3 {tot:.4f}")
