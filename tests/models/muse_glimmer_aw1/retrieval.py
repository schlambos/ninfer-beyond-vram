#!/usr/bin/env python3
"""Needle retrieval at 2K/10K/32K and near the full context, with room to answer. Filler is sized
from the measured ratio (40,855 tokens for 32,768/2/1.3*2 words -> ~1.62 tokens a word)."""
import json, random, sys, time, urllib.request

BASE, OUT, CTX = sys.argv[1], sys.argv[2], int(sys.argv[3])
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
         "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
TOK_PER_WORD = 40855 / (2 * int(32768 / 2 / 1.3))
results = []
for target in (2048, 10240, 32768, 65536, CTX - 4096):
    if target + 1024 > CTX:
        continue
    random.seed(target)
    secret = random.randint(100000, 999999)
    n = int(target / TOK_PER_WORD / 2)
    a = " ".join(random.choice(words) for _ in range(n)); b = " ".join(random.choice(words) for _ in range(n))
    doc = a + f" The secret code is {secret}. " + b
    body = {"model": "muse-glimmer-1.5", "temperature": 0, "max_tokens": 512, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": doc + "\n\nWhat is the secret code? Reply with the number only."}]}
    t0 = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=7200)
        d = json.loads(r.read()); dt = time.time() - t0
        text = d["choices"][0]["message"].get("content") or ""
        rec = {"target": target, "prompt_tokens": d["usage"]["prompt_tokens"], "total_s": round(dt, 1),
               "finish": d["choices"][0].get("finish_reason"), "retrieval_ok": str(secret) in text, "content": text[:60]}
    except Exception as e:
        rec = {"target": target, "error": str(e)}
    results.append(rec); print(json.dumps(rec), flush=True)
json.dump(results, open(OUT, "w"), indent=1)
print("RETRIEVAL_DONE", flush=True)
