# compares two check_logprobs.py runs. Before the first differing token both runs saw exactly the same
# context, so the logprob of the chosen token can be compared directly (teacher-forced up to divergence).
# At the divergence step it reports how close the top two tokens were.
import json, sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
deltas = []
gaps = []
same = 0
for x, y in zip(a, b):
    n = min(len(x["ids"]), len(y["ids"]))
    k = 0
    while k < n and x["ids"][k] == y["ids"][k]:
        k += 1
    for i in range(k):
        la = dict(map(tuple, x["steps"][i]))
        lb = dict(map(tuple, y["steps"][i]))
        t = x["ids"][i]
        deltas.append(abs(la[t] - lb[t]))
    if k == n:
        same += 1
        continue
    la = sorted((lp for _, lp in x["steps"][k]), reverse=True)
    lb = dict(map(tuple, x["steps"][k]))
    tb = y["ids"][k]
    gaps.append((la[0] - lb.get(tb, float("-inf")), k))

deltas.sort()
print(f"identical outputs: {same}/{len(a)}")
print(f"chosen-token logprob difference over {len(deltas)} shared steps: "
      f"median {deltas[len(deltas) // 2]:.5f} p99 {deltas[int(len(deltas) * 0.99)]:.5f} max {deltas[-1]:.5f}")
if gaps:
    g = sorted(gaps)
    print(f"at each divergence, run A's logprob gap between its pick and run B's pick: "
          f"min {g[0][0]:.4f} median {g[len(g) // 2][0]:.4f} max {g[-1][0]:.4f}")
    print("divergences with gap > 0.5 (would be suspicious):", [x for x in g if x[0] > 0.5])
