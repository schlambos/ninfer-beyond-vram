#!/usr/bin/env python3
"""Quick bench: N prompts x R rounds, T tokens, greedy. Parses done-lines from log offset.
Usage: bench_quick.py <logfile> [rounds] [tokens] [url] [model]"""
import json, re, statistics, sys, time, urllib.request

PROMPTS = {
    "code": "Write a Python implementation of a thread-safe LRU cache with TTL expiry, with tests.",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "thinking": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work through how much the ball costs, then generalize the trap in this puzzle.",
    "chinese": "\u7528\u4e2d\u6587\u8be6\u7ec6\u4ecb\u7ecd\u4e00\u4e0b\u957f\u57ce\u7684\u5386\u53f2\u548c\u5b83\u5728\u4e2d\u56fd\u6587\u5316\u4e2d\u7684\u610f\u4e49\u3002",
    "french": "Explique en fran\u00e7ais le fonctionnement de la photosynth\u00e8se, \u00e9tape par \u00e9tape.",
}
LOG = sys.argv[1]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 400
URL = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8080/v1/chat/completions"
MODEL = sys.argv[5] if len(sys.argv) > 5 else "NemoChonk-Nano-95B-A7B"
STATS = URL.replace("/v1/chat/completions", "/stats")
DONE = re.compile(r"req#(\d+) done \|.*?\| decode ([\d.]+) tok/s(?: \| mtp accepted (\d+)/(\d+))?")

def ask(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": TOKENS, "temperature": 0}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["usage"]["completion_tokens"]

def experts():
    try:
        with urllib.request.urlopen(STATS, timeout=60) as r:
            return json.load(r)["experts"]
    except Exception:
        return None

before = experts()
mark = len(open(LOG, errors="replace").read())
order = []
for rnd in range(ROUNDS):
    for name, p in PROMPTS.items():
        t0 = time.time()
        n = ask(p)
        order.append(name)
        print(f"  round {rnd+1} {name:>9}: {n} tok, {time.time()-t0:6.1f}s wall", flush=True)
after = experts()
time.sleep(2)
log = open(LOG, errors="replace").read()[mark:]
rows = DONE.findall(log)
print(f"\nparsed {len(rows)} done-lines for {len(order)} requests")
per = {}
acc = dr = 0
for row, name in zip(rows, order):
    rid, dec, a, d = row
    per.setdefault(name, []).append(float(dec))
    if a: acc += int(a); dr += int(d)
for name in PROMPTS:
    v = per.get(name, [])
    if v: print(f"{name:>9}: median {statistics.median(v):7.2f}  {v}")
meds = [statistics.median(v) for v in per.values() if v]
allv = [x for v in per.values() for x in v]
if meds:
    print(f"MEAN of medians: {statistics.mean(meds):.2f} tok/s (min {min(allv):.1f}, max {max(allv):.1f})")
drafted_reqs = sum(1 for r in rows if r[2])
print(f"MTP: {drafted_reqs}/{len(rows)} requests drafted; accepted {acc}/{dr} = {100*acc/max(1,dr):.1f}%")
if before and after:
    routes = after["routes"] - before["routes"]
    hits = after["hits"] - before["hits"]
    if routes:
        print(f"experts: {hits}/{routes} hit = {100*hits/routes:.1f}%; slots {after['slots']}; "
              f"moved {(after['transferred_bytes']-before['transferred_bytes'])/2**30:.1f} GiB; "
              f"cpu_routes {after['cpu_routes']-before['cpu_routes']}; "
              f"miss_read {(after.get('miss_read_bytes',0)-before.get('miss_read_bytes',0))/2**30:.2f} GiB")
