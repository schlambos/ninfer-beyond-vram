#!/usr/bin/env python3
"""Local (Mac) replay of saved requests against the AW1 live service via the tunnel."""
import json, os, sys, time, urllib.request

BASE, OUT = sys.argv[1], sys.argv[2]
OLD = "/home/matt/ninfer-lab/glimmer-run/reference-requests"
TAGS = ["fresh2k","fresh10k","coding-turn1","coding-turn2","coding-turn3","tool-turn1","tool-turn2",
        "prefix-first","prefix-reuse","sustained1024","sysdoc-first","sysdoc-reuse","verbatim-first","verbatim-repeat"]
os.makedirs(OUT, exist_ok=True)

def req(method, path, body=None, timeout=1800):
    r = urllib.request.Request(BASE + path, method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)

def get_json(path, timeout=60):
    with req("GET", path, timeout=timeout) as f:
        return json.loads(f.read().decode())

def chat(tag, body):
    before = get_json("/stats")
    with open(os.path.join(OUT, tag + "-stats-before.json"), "w") as fh: json.dump(before, fh, indent=1)
    t0 = time.time(); ttft = None; text = ""; reasoning = ""; usage = None; tool_calls = []; finish = None
    ev = {"first_reasoning_s": None, "last_reasoning_s": None, "first_content_s": None, "first_tool_s": None}
    tool_frag = []; at_ttft = None
    with req("POST", "/v1/chat/completions", body) as f:
        for line in f:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            obj = json.loads(d)
            if obj.get("usage"): usage = obj["usage"]
            now = time.time() - t0
            for ch in obj.get("choices", []):
                if ch.get("finish_reason") is not None: finish = ch["finish_reason"]
                delta = ch.get("delta", {})
                c = delta.get("content") or ""; rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls")
                if (c or rc) and ttft is None:
                    ttft = now
                    try: at_ttft = get_json("/stats")
                    except Exception: at_ttft = None
                if rc:
                    if ev["first_reasoning_s"] is None: ev["first_reasoning_s"] = now
                    ev["last_reasoning_s"] = now
                if c and ev["first_content_s"] is None: ev["first_content_s"] = now
                if tc:
                    if ev["first_tool_s"] is None: ev["first_tool_s"] = now
                    tool_frag.append(tc); tool_calls = tc
                text += c; reasoning += rc
    total = time.time() - t0
    after = get_json("/stats")
    with open(os.path.join(OUT, tag + "-stats-after.json"), "w") as fh: json.dump(after, fh, indent=1)
    if at_ttft is not None:
        with open(os.path.join(OUT, tag + "-stats-at-ttft.json"), "w") as fh: json.dump(at_ttft, fh, indent=1)
    rec = {"tag": tag, "ttft_s": ttft, "total_s": total, "usage": usage, "finish_reason": finish,
           "content": text, "reasoning": reasoning, "tool_calls": tool_calls,
           "tool_fragments": tool_frag, "events": ev}
    if usage and ttft:
        rec["prompt_tok_s_by_ttft"] = usage.get("prompt_tokens", 0) / ttft
        ct = usage.get("completion_tokens", 0)
        if ct and total > ttft: rec["gen_tok_s_after_ttft"] = (ct - 1) / (total - ttft)
    with open(os.path.join(OUT, tag + ".json"), "w") as fh: json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec.get(k) for k in ("tag","ttft_s","total_s","usage","events","gen_tok_s_after_ttft")}), flush=True)

print("health:", get_json("/health"), flush=True)
for tag in TAGS:
    with open(os.path.join(OLD, tag + "-request.json")) as fh:
        body = json.load(fh); body["model"] = "muse-glimmer-1.5"
    chat(tag, body)
print("REPLAY DONE", flush=True)