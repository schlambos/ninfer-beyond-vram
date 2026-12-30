#!/usr/bin/env python3
"""simdump5.py OUT.json URL MODEL [own]: simdump.py that also keeps each position's five most likely
tokens with their logprobs (top5), so the margin of the first choice and the rank of another
model's choice are known. Everything else (texts, echo, teacher forcing) is simdump.py's."""
import json, sys, glob, os, urllib.request
OUT, URL, MODEL = sys.argv[1:4]
TEXTS = sys.argv[4] if len(sys.argv) > 4 else None
base = os.path.expanduser("~/nemochonk-opt/unbound-calib-20261228/corpus_heldout/data")
texts = {p[len(base)+1:]: open(p, encoding="utf-8").read() for p in sorted(glob.glob(base + "/*/*.txt"))}
if TEXTS == "own":
    texts = json.load(open(os.path.expanduser("~/nemochonk-opt/stq-sim/own_answers.json")))
else:
    texts.update(json.load(open(os.path.expanduser("~/nemochonk-opt/stq-sim/mxfp4_answers.json"))))
res = {}
for name, text in texts.items():
    body = json.dumps({"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0, "echo": True,
                       "logprobs": 5, "return_tokens_as_token_ids": True}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/completions", body, {"Content-Type": "application/json"}), timeout=3600))
    lp = r["choices"][0]["logprobs"]
    top = [None if t is None else max(t.items(), key=lambda kv: kv[1])[0] for t in lp["top_logprobs"]]
    five = [None if t is None else sorted(t.items(), key=lambda kv: -kv[1])[:5] for t in lp["top_logprobs"]]
    res[name] = {"tokens": lp["tokens"], "top1": top, "lp": lp["token_logprobs"], "top5": five}
    print(name, len(top), flush=True)
json.dump(res, open(OUT, "w"))
