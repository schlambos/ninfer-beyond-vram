#!/usr/bin/env python3
"""G7 Qwen4 quality grading. Reuses AW2 harness.py / workload.py and the cases of
AW2 run_predeploy_gates.py (freeze set, tool loop) and gate_extra.py, graded for
correctness instead of byte equality with AW2's sm_89 references.

usage: quality.py BASE OUTFILE
"""
import json, re, sys
import harness
from workload import gen_doc

harness.BASE = sys.argv[1]
OUT = sys.argv[2]
res = []

def rec(name, ok, detail, r=None):
    res.append({"name": name, "ok": bool(ok), "detail": detail,
                "content": (r or {}).get("content"), "reasoning": (r or {}).get("reasoning"),
                "content_sha256": (r or {}).get("content_sha256"),
                "usage": (r or {}).get("usage")})
    print(("PASS " if ok else "FAIL ") + name, detail, flush=True)

# 1. freeze-coding: inspect the generated function before running it.
r = harness.chat([{"role": "user", "content": "Write a Python function `median_sorted(nums)` that returns the median of a non-empty sorted list of numbers. Include handling for even-length lists. Reply with only the code block."}], max_tokens=600)
m = re.search(r"```(?:python)?\n(.*?)```", r["content"], re.S)
ok = False; det = "no code block"
if m:
    det = "awaiting review"
    print(m.group(1))
rec("freeze-coding", ok, det, r)

# 2. freeze-reasoning: 300 km / 4 h = 75
r = harness.chat([{"role": "user", "content": "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed in km/h over the whole trip? Reply with only the number."}], max_tokens=600)
rec("freeze-reasoning", r["content"].strip() == "75", repr(r["content"].strip()), r)

# 3. freeze-doc2k: marker retrieval
doc = gen_doc(55, 21); t = len(doc) // 3
doc = ("BEGIN MARKER: AW2-B-0211\n\n" + doc[:t] + "\n\nMIDDLE MARKER: AW2-M-0212\n\n" + doc[t:2 * t]
       + "\n\nEND MARKER: AW2-E-0213\n\n" + doc[2 * t:])
r = harness.chat([{"role": "user", "content": "Read the long text, then answer after it.\n\nTEXT:\n" + doc + "\n\nReply with three lines: BEGIN=<code>, MIDDLE=<code>, END=<code>. Then one line: COUNT=<number of marker lines you found>."}], max_tokens=900)
c = r["content"]
ok = all(s in c for s in ("BEGIN=AW2-B-0211", "MIDDLE=AW2-M-0212", "END=AW2-E-0213", "COUNT=3"))
rec("freeze-doc2k", ok, repr(c.strip()[:120]), r)

# 4. freeze-tool: must call read_file(calc.py)
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file and return its contents",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
r = harness.chat([{"role": "user", "content": "Use the read_file tool to read calc.py, then stop. Do not answer from memory."}], max_tokens=800, tools=tools)
tc = r["tool_calls"]
ok = len(tc) >= 1 and tc[0]["function"]["name"] == "read_file" and json.loads(tc[0]["function"]["arguments"]).get("path", "").endswith("calc.py")
rec("freeze-tool", ok, json.dumps([x["function"] for x in tc]), r)

# 5. tool loop SUM=195 (AW2 run_tool_loop)
fx = {"alpha": 137, "beta": 58}
tools = [{"type": "function", "function": {"name": "get_fixture_value", "description": "Look up an integer fixture value by name ('alpha' or 'beta').",
          "parameters": {"type": "object", "properties": {"name": {"type": "string", "enum": ["alpha", "beta"]}}, "required": ["name"]}}}]
msgs = [{"role": "user", "content": "Call get_fixture_value for 'alpha' and 'beta', add the two integers returned, and reply with exact format SUM=<integer> and nothing else."}]
final = None
for _ in range(4):
    r = harness.chat(msgs, max_tokens=400, tools=tools)
    if not r["tool_calls"]:
        final = r; break
    msgs.append(r["raw"]["choices"][0]["message"])
    for t_ in r["tool_calls"]:
        k = json.loads(t_["function"]["arguments"]).get("name")
        msgs.append({"role": "tool", "tool_call_id": t_["id"], "content": json.dumps({"name": k, "value": fx.get(k)})})
rec("tool-loop", final is not None and final["content"].strip() == "SUM=195", repr(final and final["content"].strip()), final)

# 6. gate_extra: structured JSON, logprobs answer, sampling paths
r = harness.chat([{"role": "user", "content": "Return JSON with city='Paris' and population_millions=2.16."}], max_tokens=128,
                 extra={"chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_schema", "json_schema": {"name": "city_info", "schema": {
                     "type": "object", "properties": {"city": {"type": "string"}, "population_millions": {"type": "number"}},
                     "required": ["city", "population_millions"], "additionalProperties": False}}}})
try:
    p = json.loads(r["content"]); ok = p["city"] == "Paris" and abs(float(p["population_millions"]) - 2.16) < 0.1
except Exception as e:
    ok = False
rec("structured-json", ok, repr(r["content"]), r)
r = harness.chat([{"role": "user", "content": "Compute 248*37. Reply with only the integer."}], max_tokens=32,
                 extra={"chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "top_logprobs": 5})
lp = r["raw"]["choices"][0].get("logprobs") or {}
ok = r["content"].strip() == "9176" and len((lp.get("content") or [{}])[0].get("top_logprobs", [])) == 5
rec("logprobs-arith", ok, repr(r["content"].strip()), r)
for name, extra in (("wide-sampling", {"top_p": 0.95, "seed": 42}), ("narrow-topk", {"top_k": 20, "seed": 42})):
    r = harness.chat([{"role": "user", "content": "Say hello in one short sentence."}], max_tokens=32,
                     temperature=0.8 if name == "wide-sampling" else 0.7, extra=extra)
    rec(name, len((r["content"] or r["reasoning"]).strip()) > 0, "len %d" % len(r["content"] or r["reasoning"]), r)

json.dump({"base": harness.BASE, "passed": sum(x["ok"] for x in res), "total": len(res), "results": res}, open(OUT, "w"), indent=1)
print("QUALITY excluding code pending review: %d/%d" % (sum(x["ok"] for x in res[1:]), len(res)-1))
