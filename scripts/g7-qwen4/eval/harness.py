#!/usr/bin/env python3
"""AW2 Qwen4 Mac client harness. Stdlib only.
Records client TTFT (first streamed token incl reasoning), first visible
answer token, server timings/usage, full outputs and hashes.
"""
import hashlib, json, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8090"
MODEL = "Qwen4-35B-A3B"

def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def stream_chat(messages, max_tokens=256, temperature=0, tools=None, timeout=1800, extra=None):
    payload = {"model": MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "stream": True}
    if tools:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft_any = None; ttft_visible = None
    content = ""; reasoning = ""; finish = None; usage = None; timings = None
    tool_calls = {}
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            n_chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                d = ch.get("delta", {})
                rc = d.get("reasoning_content") or ""
                ct = d.get("content") or ""
                now = time.time() - t0
                if (rc or ct) and ttft_any is None:
                    ttft_any = now
                if ct and ttft_visible is None:
                    ttft_visible = now
                reasoning += rc; content += ct
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    cur = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["name"] = fn["name"]
                    if fn.get("arguments"):
                        cur["arguments"] += fn["arguments"]
                finish = ch.get("finish_reason") or finish
    total = time.time() - t0
    tcs = [tool_calls[k] for k in sorted(tool_calls)]
    return {"ttft_any_s": ttft_any, "ttft_visible_s": ttft_visible, "total_s": total,
            "content": content, "reasoning": reasoning, "finish_reason": finish,
            "usage": usage, "timings": timings, "tool_calls": tcs, "n_chunks": n_chunks,
            "content_sha256": sha(content), "reasoning_sha256": sha(reasoning)}

def chat(messages, max_tokens=256, temperature=0, tools=None, timeout=1800, extra=None):
    payload = {"model": MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens}
    if tools:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
    total = time.time() - t0
    resp = json.loads(body)
    ch = resp["choices"][0]
    msg = ch.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return {"total_s": total, "content": content, "reasoning": reasoning,
            "finish_reason": ch.get("finish_reason"), "usage": resp.get("usage"),
            "timings": resp.get("timings"), "tool_calls": msg.get("tool_calls") or [],
            "content_sha256": sha(content), "reasoning_sha256": sha(reasoning),
            "raw": resp}
