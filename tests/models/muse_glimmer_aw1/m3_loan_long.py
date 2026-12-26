#!/usr/bin/env python3
import json
import random
import sys
import time
import urllib.request
import urllib.error

base, out = sys.argv[1], sys.argv[2]
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
         "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
random.seed(70001)
secret = 731942
# About 70k tokens with the same roughly 1.6 tokens/word mix used by the retrieval harness.
n = 22000
a = " ".join(random.choice(words) for _ in range(n))
b = " ".join(random.choice(words) for _ in range(n))
doc = a + f" The secret code is {secret}. " + b

def post(body, timeout=7200):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())

results = []
t0 = time.time()
long_body = {"model": "muse-glimmer-1.5", "temperature": 0, "max_tokens": 512,
             "reasoning_effort": "low", "messages": [{"role": "user", "content":
             doc + "\n\nWhat is the secret code? Reply with the number only."}]}
try:
    d = post(long_body)
    text = d["choices"][0]["message"].get("content") or ""
    results.append({"case": "long", "seconds": round(time.time() - t0, 2),
                    "prompt_tokens": d.get("usage", {}).get("prompt_tokens"),
                    "content": text, "ok": str(secret) in text,
                    "finish": d["choices"][0].get("finish_reason")})
except Exception as e:
    detail = ""
    if isinstance(e, urllib.error.HTTPError):
        detail = e.read().decode("utf-8", "replace")
    results.append({"case": "long", "error": repr(e), "detail": detail, "ok": False})

t0 = time.time()
try:
    d = post({"model": "muse-glimmer-1.5", "temperature": 0, "max_tokens": 512,
              "reasoning_effort": "low", "messages": [{"role": "user", "content":
              "Say hello in French. One word."}]})
    text = d["choices"][0]["message"].get("content") or ""
    results.append({"case": "short-after-long", "seconds": round(time.time() - t0, 2),
                    "content": text, "ok": "onjour" in text,
                    "finish": d["choices"][0].get("finish_reason")})
except Exception as e:
    detail = ""
    if isinstance(e, urllib.error.HTTPError):
        detail = e.read().decode("utf-8", "replace")
    results.append({"case": "short-after-long", "error": repr(e), "detail": detail, "ok": False})
json.dump(results, open(out, "w"), indent=1)
print(json.dumps(results, indent=2), flush=True)
sys.exit(0 if all(r.get("ok") for r in results) else 1)
