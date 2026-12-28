#!/usr/bin/env python3
"""Compact decode benchmark for the G7 Qwen4 optimization sprint.

usage: qbench.py --port 8080 --reqdir DIR --outdir DIR --plan "a,b;b,c"
"""
import argparse
import hashlib
import http.client
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--reqdir", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--plan", required=True)
ap.add_argument("--gap", type=float, default=2.0)
a = ap.parse_args()

out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
res = open(out / "results.jsonl", "a", buffering=1)


def run(name, rnd):
    body = json.loads((Path(a.reqdir) / (name + ".json")).read_text())
    data = json.dumps(body).encode()
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=3000)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=data,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    usage = {}
    t_first = t_last = None
    text = []
    status = r.status
    try:
        while True:
            line = r.readline()
            if not line:
                break
            now = time.time()
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            pl = line[6:].strip()
            if pl == "[DONE]":
                break
            try:
                obj = json.loads(pl)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            dl = ch[0].get("delta") or {}
            rc = dl.get("reasoning_content") or ""
            ct = dl.get("content") or ""
            if rc or ct:
                if t_first is None:
                    t_first = now
                t_last = now
                text.append(rc or ct)
    except Exception as e:
        status = "error:%r" % (e,)
    t_end = time.time()
    try:
        c.close()
    except Exception:
        pass
    ct_ = usage.get("completion_tokens", 0)
    dec = (t_last - t_first) if (t_first and t_last and t_last > t_first) else None
    row = {
        "name": name,
        "round": rnd,
        "status": status,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": ct_,
        "ttft_s": (t_first - t0) if t_first else None,
        "wall_s": t_end - t0,
        "decode_tok_s": ((ct_ - 1) / dec) if dec and ct_ > 1 else None,
        "text_sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16],
    }
    res.write(json.dumps(row) + "\n")
    ttft = row["ttft_s"]
    dk = row["decode_tok_s"]
    print("[%s] r%d %s pt=%s ct=%s ttft=%s dec=%s sha=%s" % (
        time.strftime("%H:%M:%S"), rnd, name, row["prompt_tokens"], ct_,
        ("%.3f" % ttft) if ttft else "NA",
        ("%.2f" % dk) if dk else "NA",
        row["text_sha"]), flush=True)
    return row


for rnd, rtxt in enumerate(a.plan.split(";"), 1):
    for name in [x for x in rtxt.split(",") if x]:
        run(name, rnd)
        time.sleep(a.gap)
