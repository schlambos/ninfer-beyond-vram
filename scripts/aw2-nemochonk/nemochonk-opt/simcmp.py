#!/usr/bin/env python3
"""simcmp.py REF.json TEST.json: share of positions whose most likely next token is the same."""
import json, sys, collections
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
dom = collections.defaultdict(lambda: [0, 0]); tot = [0, 0]; nll = [0.0, 0.0, 0]
for k in a:
    ta, tb = a[k], b[k]
    n = min(len(ta["tokens"]), len(tb["tokens"])) - 1
    assert ta["tokens"][:n] == tb["tokens"][:n], k
    ta = {x: v[:n + 1] for x, v in ta.items()}; tb = {x: v[:n + 1] for x, v in tb.items()}
    d = k.split("/")[0]
    for i in range(1, len(ta["top1"]) - 1):  # the last echo record is the generated token
        same = ta["top1"][i] == tb["top1"][i]
        dom[d][0] += same; dom[d][1] += 1; tot[0] += same; tot[1] += 1
        if ta["lp"][i] is not None and tb["lp"][i] is not None:
            nll[0] -= ta["lp"][i]; nll[1] -= tb["lp"][i]; nll[2] += 1
for d, (s, n) in sorted(dom.items()): print(f"{d:>16}: {100*s/n:6.2f} %  ({s}/{n})")
print(f"{'ALL':>16}: {100*tot[0]/tot[1]:6.2f} %  ({tot[0]}/{tot[1]})")
print(f"mean NLL ref {nll[0]/nll[2]:.4f}  test {nll[1]/nll[2]:.4f}  over {nll[2]} tokens")
