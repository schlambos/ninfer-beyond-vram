#!/usr/bin/env python3
"""AW1 Glimmer validation against a running ninfer-serve: prefill/TTFT at 2K/10K/32K, chat, tool
round trip, structured output, reasoning effort, cancellation, idle wake, prefix reuse, long-context
retrieval. Writes JSON lines to OUT. Usage: validate.py BASE OUT [max_ctx]"""
import json, random, sys, time, urllib.request, threading

BASE, OUT = sys.argv[1], sys.argv[2]
MAXCTX = int(sys.argv[3]) if len(sys.argv) > 3 else 32768
results = []


def post(path, body, timeout=3600, stream=False):
    r = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), method="POST",
                               headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


def chat(name, messages, max_tokens=128, **extra):
    body = {"model": "muse-glimmer-1.5", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra)
    t0 = time.time(); ttft = None; text = ""; reasoning = ""; calls = {}; usage = None; finish = None
    with post("/v1/chat/completions", body) as f:
        for line in f:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                if ttft is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                    ttft = time.time() - t0
                text += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function", {})
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    total = time.time() - t0
    gen = (usage or {}).get("completion_tokens", 0)
    prompt = (usage or {}).get("prompt_tokens", 0)
    rec = {"case": name, "ttft_s": round(ttft or total, 3), "total_s": round(total, 3),
           "prompt_tokens": prompt, "completion_tokens": gen,
           "prefill_tok_s": round(prompt / ttft, 1) if ttft else None,
           "decode_tok_s": round((gen - 1) / (total - ttft), 2) if ttft and gen > 1 and total > ttft else None,
           "finish": finish, "content": text[:400], "reasoning_chars": len(reasoning),
           "tool_calls": list(calls.values())}
    results.append(rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("content",)}), flush=True)
    return rec


random.seed(3)
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
         "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()


def filler(tokens):
    # ~1.3 tokens a word for this vocabulary
    return " ".join(random.choice(words) for _ in range(int(tokens / 1.3)))


# 1. Basic chat and correctness.
chat("chat-capital", [{"role": "user", "content": "What is the capital of France? Reply with only the city name."}],
     32, reasoning_effort="low")
# 2. Reasoning effort.
for effort in ("low", "high"):
    chat(f"effort-{effort}", [{"role": "user", "content": "How many prime numbers are there below 30? Answer with the number."}],
         256, reasoning_effort=effort)
# 3. Tool round trip.
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = chat("tool-call", [{"role": "user", "content": "What's the weather in Oslo right now? Use the tool."}],
         192, tools=tools, reasoning_effort="low")
if r["tool_calls"]:
    tc = r["tool_calls"][0]
    chat("tool-result", [{"role": "user", "content": "What's the weather in Oslo right now? Use the tool."},
                         {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": tc}]},
                         {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"temp_c": -3, "sky": "snow"})}],
         128, tools=tools, reasoning_effort="low")
# 4. Structured output (the server starts with --structured-output).
try_chat = chat
def safe(name, *a, **k):
    try:
        return chat(name, *a, **k)
    except Exception as e:
        rec = {"case": name, "error": str(e)}; results.append(rec); print(json.dumps(rec), flush=True)
        return {"content": "", "tool_calls": []}
safe("json-schema", [{"role": "user", "content": "Give me a person named Ada aged 36 as JSON."}], 128,
     reasoning_effort="low",
     response_format={"type": "json_schema", "json_schema": {"name": "p", "strict": True, "schema": {
         "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
         "required": ["name", "age"], "additionalProperties": False}}})
# 5. Prefill / TTFT at 2K, 10K, 32K, and prefix reuse of the 10K prompt.
for size in (2048, 10240, 32768):
    if size + 256 > MAXCTX:
        continue
    secret = random.randint(100000, 999999)
    doc = filler(size // 2) + f" The secret code is {secret}. " + filler(size // 2)
    r = chat(f"prefill-{size // 1024}k", [{"role": "user", "content": doc + "\n\nWhat is the secret code? Reply with the number only."}],
             48, reasoning_effort="low")
    r["retrieval_ok"] = str(secret) in r["content"]
    print(json.dumps({"case": r["case"], "retrieval_ok": r["retrieval_ok"]}), flush=True)
    if size == 10240:
        r2 = chat("prefix-reuse-10k", [{"role": "user", "content": doc + "\n\nWhat is the secret code? Reply with the number only."}],
                  48, reasoning_effort="low")
        r2["retrieval_ok"] = str(secret) in r2["content"]
# 6. Cancellation: start a long reply and drop the connection after 3 s, then check the server answers.
def cancel():
    body = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": "Write a 2000-word story."}],
            "max_tokens": 2000, "stream": True}
    try:
        f = post("/v1/chat/completions", body, timeout=30)
        t0 = time.time()
        for _ in f:
            if time.time() - t0 > 3:
                break
        f.close()
    except Exception as e:
        print(json.dumps({"case": "cancel", "error": str(e)}))
cancel()
time.sleep(2)
chat("after-cancel", [{"role": "user", "content": "Say OK."}], 16, reasoning_effort="low")
# 7. Idle wake: 90 s idle, then a request.
time.sleep(90)
chat("idle-wake", [{"role": "user", "content": "Say OK."}], 16, reasoning_effort="low")
json.dump(results, open(OUT, "w"), indent=1)
print("VALIDATE_DONE", flush=True)
