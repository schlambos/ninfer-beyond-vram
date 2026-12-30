#!/usr/bin/env python3
"""pathcheck.py URL MODEL TEXT_FILE [MAX_TOKENS]: does the decode path choose what the scoring
path would choose? Generates greedily, then scores prompt + generation teacher-forced and compares
the scored first choice at each generated position with the token the decoder produced."""
import json, sys, urllib.request

URL, MODEL, PATH = sys.argv[1:4]
MAX = int(sys.argv[4]) if len(sys.argv) > 4 else 300
text = open(PATH, encoding="utf-8").read()


def post(body):
    req = urllib.request.Request(URL.rstrip("/") + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())["choices"][0]


def score(prompt):
    lp = post({"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "echo": True,
               "logprobs": 1, "return_tokens_as_token_ids": True})["logprobs"]
    top = [None if t is None else max(t.items(), key=lambda kv: kv[1])[0] for t in lp["top_logprobs"]]
    return lp["tokens"], top


gen = post({"model": MODEL, "prompt": text, "max_tokens": MAX, "temperature": 0, "logprobs": 1,
            "return_tokens_as_token_ids": True})
g_tokens = gen["logprobs"]["tokens"]
g_text = gen["text"]
prompt_tokens, _ = score(text)
tokens, top = score(text + g_text)
start = None
for o in range(len(tokens) - len(g_tokens) + 1):
    if tokens[o:o + len(g_tokens)] == g_tokens:
        start = o
        break
print("generated", len(g_tokens), "tokens; prompt tokens", len(prompt_tokens), "scored", len(tokens))
if start is None:
    print("the scored text does not retokenize to the generated tokens; no comparison")
    sys.exit(0)
same = sum(top[start + i] == g_tokens[i] for i in range(1, len(g_tokens)))
print(f"decode choice equals scored first choice at {same}/{len(g_tokens) - 1} generated positions")
differ = [i for i in range(1, len(g_tokens)) if top[start + i] != g_tokens[i]]
print("first differing positions:", differ[:10])
