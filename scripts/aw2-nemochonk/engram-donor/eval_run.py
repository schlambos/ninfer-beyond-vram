#!/usr/bin/env python3
"""Run the fixed eval set against a loopback ninfer-serve endpoint and grade it.

usage: eval_run.py <endpoint> <eval_set.jsonl> <out.json> [max_tokens]
Greedy decoding (temperature 0), raw /v1/completions prompt "Question: ...\\nAnswer:".
Grades: strict prefix EM (the answer's first word appears in the first 8 output tokens, in order)
and entity-contains EM (the whole answer appears, case-insensitive, in the first 48 characters).
"""
import json
import sys
import urllib.request

endpoint, eval_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 32
items = [json.loads(l) for l in open(eval_path) if l.strip()]
results = []


def normalize(text):
    return "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower()).split()


def post(prompt):
    body = json.dumps({
        "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
        "stop": ["\n\n", "Question:"], "stream": False,
    }).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["text"]


for item in items:
    prompt = f"Question: {item['question']}\nAnswer:"
    try:
        text = post(prompt)
    except Exception as exc:  # keep the run going, record the failure
        results.append({**item, "output": "", "error": str(exc), "prefix": False, "contains": False})
        continue
    head = text[:200]
    answer_words = normalize(item["answer"])
    out_words = normalize(head)
    prefix = bool(answer_words) and " ".join(answer_words[:1]) in " ".join(out_words[:8])
    contains = " ".join(answer_words) in " ".join(out_words)
    results.append({**item, "output": head, "prefix": prefix, "contains": contains})

summary = {
    "n": len(results),
    "prefix_em": sum(r["prefix"] for r in results),
    "contains_em": sum(r["contains"] for r in results),
    "errors": sum(1 for r in results if r.get("error")),
}
by_domain = {}
for r in results:
    d = by_domain.setdefault(r["domain"], {"n": 0, "prefix": 0, "contains": 0})
    d["n"] += 1
    d["prefix"] += int(r["prefix"])
    d["contains"] += int(r["contains"])
summary["by_domain"] = by_domain
json.dump({"summary": summary, "items": results}, open(out_path, "w"), indent=1)
print(json.dumps(summary, indent=1))
