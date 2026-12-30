#!/usr/bin/env python3
"""margin.py REF.json TEST.json: simcmp.py's agreement, and where the first choices differ, how
close the test's choice was. Uses the test's top5 (simdump5.py); a dump without top5 still gives
the agreement and the mean NLL."""
import json, sys, collections

a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
buckets = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 1e9)]
by_margin = {x: [0, 0] for x in buckets}
rank = collections.Counter()
tot = [0, 0]
nll = [0.0, 0.0, 0]
for k in a:
    ta, tb = a[k], b[k]
    n = min(len(ta["tokens"]), len(tb["tokens"])) - 1
    assert ta["tokens"][:n] == tb["tokens"][:n], k
    for i in range(1, n):
        same = ta["top1"][i] == tb["top1"][i]
        tot[0] += same
        tot[1] += 1
        if ta["lp"][i] is not None and tb["lp"][i] is not None:
            nll[0] -= ta["lp"][i]
            nll[1] -= tb["lp"][i]
            nll[2] += 1
        five = tb.get("top5", [None] * (n + 1))[i]
        if not five:
            continue
        margin = five[0][1] - five[1][1]
        for lo, hi in buckets:
            if lo <= margin < hi:
                by_margin[(lo, hi)][0] += same
                by_margin[(lo, hi)][1] += 1
                break
        if not same:
            ids = [t for t, _ in five]
            rank[ids.index(ta["top1"][i]) + 1 if ta["top1"][i] in ids else 0] += 1
print(f"agreement {100*tot[0]/tot[1]:.2f} % ({tot[0]}/{tot[1]})")
print(f"mean NLL ref {nll[0]/nll[2]:.4f} test {nll[1]/nll[2]:.4f} over {nll[2]} tokens")
print("by test margin (top1 - top2 logprob): agreement, share of positions")
for (lo, hi), (s, c) in by_margin.items():
    if c:
        print(f"  [{lo:4.2f}, {hi:5.2f}): {100*s/c:6.2f} % ({s}/{c})  {100*c/tot[1]:5.1f} % of positions"
              f"  {100*(c-s)/max(tot[1]-tot[0],1):5.1f} % of differences")
differ = tot[1] - tot[0]
if differ:
    print("rank of the reference's choice in the test's five most likely, among differences")
    for r in sorted(rank):
        print(f"  rank {r if r else '>5'}: {rank[r]} ({100*rank[r]/differ:.1f} %)")
