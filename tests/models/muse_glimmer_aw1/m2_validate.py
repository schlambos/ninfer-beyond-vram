#!/usr/bin/env python3
"""AW1 Glimmer M2 functional checks against a running ninfer-serve (supplemental to the unchanged
14-case replay). Each check records PASS/FAIL with its evidence; the exit status is nonzero if any
check fails. Usage: m2_validate.py BASE OUT.json"""
import json, sys, threading, time, urllib.request

BASE, OUT = sys.argv[1], sys.argv[2]
MODEL = "muse-glimmer-1.5"
results = []
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression",
          "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]


def post(body, timeout=1800):
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


def chat(messages, max_tokens, **extra):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra)
    t0 = time.time(); ttft = None; first_visible = None; text = ""; reasoning = ""; calls = {}
    usage = None; finish = None
    with post(body) as f:
        for line in f:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                tc = delta.get("tool_calls") or []
                now = time.time() - t0
                if ttft is None and (c or rc or tc):
                    ttft = now
                if first_visible is None and (c or tc):
                    first_visible = now
                text += c; reasoning += rc
                for t in tc:
                    e = calls.setdefault(t.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    e["id"] += t.get("id") or ""
                    fn = t.get("function", {})
                    e["name"] += fn.get("name") or ""
                    e["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    return {"ttft_s": round(ttft or 0, 3), "first_visible_s": round(first_visible or 0, 3),
            "total_s": round(time.time() - t0, 3), "content": text, "reasoning_chars": len(reasoning),
            "tool_calls": [calls[k] for k in sorted(calls)], "finish": finish, "usage": usage}


def check(name, ok, rec):
    rec = dict(rec, case=name, result="PASS" if ok else "FAIL")
    results.append(rec)
    print(json.dumps({k: (v[:200] if isinstance(v, str) else v) for k, v in rec.items()}), flush=True)


def safe(name, fn):
    try:
        fn()
    except Exception as e:  # a failed request is a failed check
        check(name, False, {"error": repr(e)})


def capital():
    r = chat([{"role": "user", "content": "What is the capital of France? Reply with only the city name."}], 256)
    check("chat", "Paris" in r["content"] and r["finish"] == "stop", r)


def effort():
    q = [{"role": "user", "content": "Is 391 prime? Answer yes or no with one short reason."}]
    lo = chat(q, 1024, reasoning_effort="low")
    hi = chat(q, 2048, reasoning_effort="high")
    ok = lo["finish"] == "stop" and hi["finish"] == "stop" and "no" in (lo["content"] + hi["content"]).lower() \
        and hi["reasoning_chars"] > lo["reasoning_chars"]
    check("reasoning-low-high", ok, {"low": lo, "high": hi})


def schema():
    fmt = {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": {
        "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"], "additionalProperties": False}}}
    r = chat([{"role": "user", "content": "Ada Lovelace was 36 when she died. Give her name and that age."}], 1024,
             response_format=fmt, reasoning_effort="low")
    try:
        obj = json.loads(r["content"])
        ok = set(obj) == {"name", "age"} and isinstance(obj["age"], int) and obj["age"] == 36
    except ValueError:
        ok = False
    check("json-schema", ok, r)


def chicago():
    # The M1 replay's case: two independent tools. Every call must be complete, with no protocol
    # text leaking into the content; then a true round trip with the model's own call ids.
    q = [{"role": "user", "content": "What is the weather in Chicago right now, and what is 17*23+5? "
                                     "Use the available tools if they help."}]
    r = chat(q, 2048, tools=TOOLS)
    calls = r["tool_calls"]
    leak = "<atem" in r["content"] or "function_calls" in r["content"]
    parsed = []
    for c in calls:
        try:
            parsed.append((c["name"], json.loads(c["arguments"]), c["id"]))
        except ValueError:
            parsed.append((c["name"], None, c["id"]))
    ok = r["finish"] == "tool_calls" and calls and not leak and all(a is not None and i for _, a, i in parsed)
    check("tool-call-chicago", ok, dict(r, leaked_protocol_text=leak))
    if not calls:
        return
    msgs = q + [{"role": "assistant", "content": r["content"] or "",
                 "tool_calls": [{"id": c["id"], "type": "function",
                                 "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]}]
    for name, args, cid in parsed:
        value = {"temperature_c": 3, "conditions": "light snow"} if name == "get_weather" else {"value": 396}
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(value)})
    r2 = chat(msgs, 2048, tools=TOOLS)
    more = r2["tool_calls"]
    if more and r2["finish"] == "tool_calls":
        # A sequential caller: answer its next call too, with its own id.
        msgs.append({"role": "assistant", "content": r2["content"] or "",
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"]}} for c in more]})
        for c in more:
            value = {"temperature_c": 3, "conditions": "light snow"} if c["name"] == "get_weather" else {"value": 396}
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(value)})
        r2 = chat(msgs, 2048, tools=TOOLS)
    text = r2["content"].lower()
    ok2 = r2["finish"] == "stop" and "396" in text and ("snow" in text or "3" in text) and "<atem" not in text
    check("tool-round-trip", ok2, r2)


def cancel():
    body = {"model": MODEL, "messages": [{"role": "user", "content": "Write a 2000-word essay on rivers."}],
            "max_tokens": 4000, "stream": True}
    f = post(body)
    got = 0
    for line in f:
        if line.startswith(b"data:"):
            got += 1
        if got > 40:
            break
    f.close()
    time.sleep(2)
    r = chat([{"role": "user", "content": "What is 12 times 12? Reply with the number."}], 1024,
             reasoning_effort="low")
    check("cancel-then-answer", "144" in r["content"] and r["finish"] == "stop", dict(r, streamed_before_cancel=got))


def idle():
    time.sleep(90)
    r = chat([{"role": "user", "content": "Name the largest planet in the solar system. One word."}], 1024,
             reasoning_effort="low")
    check("idle-wake-90s", "jupiter" in r["content"].lower() and r["finish"] == "stop", r)


for name, fn in [("chat", capital), ("reasoning-low-high", effort), ("json-schema", schema),
                 ("tool-call-chicago", chicago), ("cancel-then-answer", cancel), ("idle-wake-90s", idle)]:
    safe(name, fn)
json.dump(results, open(OUT, "w"), indent=1)
failed = [r["case"] for r in results if r["result"] != "PASS"]
print("VALIDATE", "OK" if not failed else "FAILED " + ",".join(failed))
sys.exit(1 if failed else 0)
