#!/usr/bin/env python3
"""AW1 M2 short/incremental prefill screen against a running ninfer-serve: a cached base turn, then
the same conversation plus a user turn of about N new tokens; records prompt/cached tokens from usage
(actual new rows = prompt - cached) and the time to the first streamed token with max_tokens 1.
Usage: rows_screen.py BASE OUT.jsonl N [N ...]"""
import json, sys, time, urllib.request
BASE, OUT, NS = sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]]
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november "
         "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
system = "You are a careful assistant. " + " ".join(words * 8)
def req(messages):
    body = {"model": "muse-glimmer-1.5", "messages": messages, "max_tokens": 1, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low"}
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(r, timeout=600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            if first is None and d.get("choices"): first = time.time() - t0
    return first, time.time() - t0, usage
with open(OUT, "a") as out:
    for n in NS:
        base = [{"role": "system", "content": system}, {"role": "user", "content": "Say ok."}]
        req(base)  # cache the base
        extra = " ".join(words[i % len(words)] for i in range(max(1, int(n * 0.75))))
        first, total, u = req(base + [{"role": "assistant", "content": "ok"},
                                      {"role": "user", "content": "Count these words: " + extra}])
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        rec = {"n_target": n, "prompt": u["prompt_tokens"], "cached": cached,
               "new_rows": u["prompt_tokens"] - cached, "ttft_s": round(first, 3), "total_s": round(total, 3)}
        out.write(json.dumps(rec) + "\n"); out.flush(); print(json.dumps(rec), flush=True)
