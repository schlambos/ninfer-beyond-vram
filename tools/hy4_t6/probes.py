#!/usr/bin/env python3
"""Runnable probes against a NInfer server: functional checks, prefix-reuse cases, the parser
budget and the parity captures. Nothing here is a benchmark: it records what the server did.

Every probe sends what the Milestone 4 evidence scripts sent (same prompts, same budgets, same
grader) and adds what they did not check: the tool call is returned under the id the server
emitted (no fallback id), the request after a cancellation is sent at once (no sleep), the
prefix-reuse cases that differ only in where the shared text sits, and the parity captures that
keep each position's top log-probabilities. /stats snapshots are saved around parity and after
functional runs so stats_delta.py can compute exact intervals.

Point --base ONLY at an integrator-owned private listener (e.g. http://127.0.0.1:18080), never
at the live M4 service on 127.0.0.1:8080. On connection refusal or socket errors the tool fails
cleanly (exit code 2, actionable message, no traceback, sockets closed).

Server modes for parity are launch-time server settings, not OpenAI request fields:
  plain:    server started with --spec none (and same artifact/engram/mirror flags as M4)
  drafted:  M4 server defaults (--lookup-ngram 8, --lookup-draft-tokens 4, DFly env as serve script)
  raw-head: --expert-route-bias untouched; raw head selection is a build/model option of the
            server (this flag labels the output directory and metadata, never fakes server mode).
logprobs/top_logprobs on /v1/chat/completions: M4 openai_chat_request.cpp accepts logprobs boolean
and top_logprobs integer in [0, kMaximumTokenLogprobs=20] (top_logprobs > 0 requires logprobs=true).
M4 response entries carry "token", "logprob" and "bytes" arrays; streaming logprobs sit on choice.logprobs.

Usage:
  probes.py --base http://127.0.0.1:18080 functional --out DIR
  probes.py --base URL parity --out DIR [--mode plain|drafted|adaptive|raw-head] [--top-logprobs 20]
  probes.py --base URL parser --out DIR [--tasks /path/tasks.py]
  probes.py --base URL stats --out DIR
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

MODEL = os.environ.get("MODEL", "Hy4.1-flash-Q4_K_M")

CODE = ("Write a Python function to compute the longest common subsequence of two strings. "
        "Return only the code.")
MATH = ("Solve step by step: A train travels 180 km at 60 km/h and returns at 90 km/h. What is "
        "its average speed?")
PROSE = ("Explain in one clear paragraph how public-key cryptography enables digital signatures.")
JSONP = ("Output a valid JSON object with keys 'planet', 'moons' (array of 3 strings), and "
         "'mass_kg' (number) for Jupiter. Output only JSON.")
PARITY = [("code", CODE, False), ("math", MATH, True), ("prose", PROSE, False), ("json", JSONP, False)]

SHARED = "System specification document: " + " ".join(
    f"Clause {i}: telemetry node {i} reports status nominal." for i in range(40))


class ProbeError(Exception):
    """Clean, actionable probe failure (connection refused, socket error, bad server reply)."""


def parse_base(base):
    raw = base if "://" in base else "http://" + base
    u = urlsplit(raw)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ProbeError(f"invalid --base URL {base!r}: expected http://host:port")
    port = u.port or (443 if u.scheme == "https" else 80)
    scheme = u.scheme
    host = u.hostname
    clean = f"{scheme}://{host}:{port}{u.path.rstrip('/')}"
    return scheme, host, port, clean


def connection_failure(base, err):
    _, host, port, clean = parse_base(base)
    return ProbeError(
        f"cannot reach server at {clean} ({type(err).__name__}: {err}). "
        f"Start an integrator-owned private NInfer listener on 127.0.0.1:{port} (never probe the "
        f"live service on port 8080), confirm the model and --host/--port arguments, then re-run."
    )


def post_stream(base, path, body, timeout=1800):
    scheme, host, port, _ = parse_base(base)
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return conn, resp
    except (OSError, socket.timeout, TimeoutError, http.client.HTTPException) as err:
        try:
            conn.close()
        except Exception:
            pass
        raise connection_failure(base, err) from None


def chat_stream(base, messages, max_tokens=384, temp=0.0, thinking=False, tools=None,
                logprobs=False, seed=1234, top_logprobs=20):
    if top_logprobs < 1 or top_logprobs > 20:
        raise ProbeError(f"top_logprobs {top_logprobs} outside M4's supported 1..20 range")
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temp,
            "stream": True, "stream_options": {"include_usage": True}, "seed": seed}
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if tools is not None:
        body["tools"] = tools
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    t0 = time.time()
    out = {"content": "", "reasoning": "", "tool_calls": {}, "usage": {}, "timings": {},
           "finish_reason": None, "chunks": 0, "first_any": None, "first_visible": None,
           "top": [], "tokens": [], "events": [], "sse_ok": True, "done": False,
           "top_logprobs_requested": top_logprobs if logprobs else 0}
    conn = resp = None
    try:
        conn, resp = post_stream(base, "/v1/chat/completions", body)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if not line.startswith("data: "):
                out["sse_ok"] = False
                continue
            payload = line[6:]
            if payload == "[DONE]":
                out["done"] = True
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                out["sse_ok"] = False
                continue
            out["chunks"] += 1
            out["events"].append({"t": round(time.time() - t0, 4), "keys": sorted(d.keys())})
            if d.get("usage"):
                out["usage"] = d["usage"]
            if d.get("timings"):
                out["timings"] = d["timings"]
            for c in d.get("choices", []):
                if c.get("finish_reason"):
                    out["finish_reason"] = c["finish_reason"]
                delta = c.get("delta", {})
                rc, cc = delta.get("reasoning_content") or "", delta.get("content") or ""
                if (rc or cc) and out["first_any"] is None:
                    out["first_any"] = round(time.time() - t0, 4)
                if cc and out["first_visible"] is None:
                    out["first_visible"] = round(time.time() - t0, 4)
                out["reasoning"] += rc
                out["content"] += cc
                # The log-probability entries ride on the choice (OpenAI's shape); a server that
                # puts them on the delta is read too.
                entries = (c.get("logprobs") or {}).get("content") or \
                          (delta.get("logprobs") or {}).get("content") or []
                for lp in entries:
                    out["tokens"].append(lp.get("token"))
                    out["top"].append([{"id": t.get("bytes"), "logprob": t.get("logprob")}
                                       for t in lp.get("top_logprobs", [])])
                for tc in delta.get("tool_calls") or []:
                    cur = out["tool_calls"].setdefault(tc.get("index", 0),
                                                       {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["arguments"] += fn["arguments"]
    except (OSError, socket.timeout, TimeoutError, http.client.HTTPException) as err:
        raise connection_failure(base, err) from None
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    out["wall"] = round(time.time() - t0, 3)
    out["tool_calls"] = [out["tool_calls"][k] for k in sorted(out["tool_calls"])]
    out["cached"] = (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    out["prompt_tokens"] = out["usage"].get("prompt_tokens", 0)
    out["completion_tokens"] = out["usage"].get("completion_tokens", 0)
    return out


def fetch_stats(base):
    _, _, _, clean = parse_base(base)
    try:
        with urllib.request.urlopen(f"{clean}/stats", timeout=60) as r:
            return json.loads(r.read())
    except (OSError, socket.timeout, TimeoutError, urllib.error.URLError,
            json.JSONDecodeError) as err:
        raise connection_failure(base, err) from None


def tokenize(base, text):
    _, _, _, clean = parse_base(base)
    try:
        with urllib.request.urlopen(urllib.request.Request(
                f"{clean}/tokenize", data=json.dumps({"content": text}).encode(),
                headers={"Content-Type": "application/json"}), timeout=60) as r:
            return json.loads(r.read())["tokens"]
    except (OSError, socket.timeout, TimeoutError, urllib.error.URLError) as err:
        raise connection_failure(base, err) from None


def run_functional(base, out_dir):
    out = {}
    # 1. Streaming: every line is an SSE data line, the stream ends with [DONE], usage arrives.
    s = chat_stream(base, [{"role": "user", "content":
                            "What are the capitals of Australia and South Korea? One sentence."}],
                    max_tokens=48, thinking=False)
    out["streaming"] = {"content": s["content"], "sse_ok": s["sse_ok"], "done": s["done"],
                        "chunks": s["chunks"], "first_token": s["first_any"],
                        "first_visible": s["first_visible"], "wall": s["wall"],
                        "finish_reason": s["finish_reason"],
                        "ok": s["sse_ok"] and s["done"] and "Canberra" in s["content"]
                        and "Seoul" in s["content"]}

    # 2. Tool call and return under the id the server emitted; a missing id fails the probe.
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
    m0 = [{"role": "user", "content": "What is the weather in Paris in celsius right now? Use the tool."}]
    t1 = chat_stream(base, m0, max_tokens=512, thinking=None, tools=tools)
    call_ok = bool(t1["tool_calls"]) and t1["tool_calls"][0]["name"] == "get_weather"
    emitted_id = t1["tool_calls"][0]["id"] if t1["tool_calls"] else ""
    rt_ok, answer, cached = False, "", 0
    if call_ok and emitted_id:
        m1 = m0 + [{"role": "assistant", "content": t1["content"] or None,
                    "tool_calls": [{"id": emitted_id, "type": "function",
                                    "function": {"name": t1["tool_calls"][0]["name"],
                                                 "arguments": t1["tool_calls"][0]["arguments"]}}]},
                   {"role": "tool", "tool_call_id": emitted_id,
                    "content": json.dumps({"city": "Paris", "temp_c": 14,
                                           "condition": "partly cloudy"})}]
        t2 = chat_stream(base, m1, max_tokens=256, thinking=None, tools=tools)
        answer, cached = t2["content"], t2["cached"]
        rt_ok = "14" in answer and "Paris" in answer
    out["tool_roundtrip"] = {"call_ok": call_ok, "emitted_id": emitted_id,
                             "id_returned_verbatim": bool(emitted_id),
                             "roundtrip_ok": rt_ok, "final_answer": answer[:300],
                             "turn2_cached_tokens": cached}

    # 3. Cancellation: close the socket mid-stream, then send the next request at once.
    body = {"model": MODEL, "messages": [{"role": "user",
                                          "content": "Write a 500-word essay about ocean tides."}],
            "max_tokens": 512, "temperature": 0.0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    _, host, port, _ = parse_base(base)
    conn_cls = http.client.HTTPSConnection if parse_base(base)[0] == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=30)
    resp = None
    chunks = 0
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        for _ in range(12):
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data: "):
                chunks += 1
    except (OSError, socket.timeout, TimeoutError, http.client.HTTPException) as err:
        raise connection_failure(base, err) from None
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass
    t_cancel = time.time()
    after = chat_stream(base, [{"role": "user", "content": "Reply with exactly OK."}],
                        max_tokens=16, thinking=False)
    out["cancellation"] = {"aborted_after_chunks": chunks,
                           "post_cancel_first_token_s": after["first_any"],
                           "post_cancel_wall_s": after["wall"],
                           "post_cancel_answer": after["content"],
                           "ok": "OK" in after["content"].upper()}

    # 4. Prefix reuse. (a) the Milestone 4 case, unchanged: one user message, two questions.
    p1 = chat_stream(base, [{"role": "user", "content": SHARED + " Question A: what status do nodes report?"}],
                     max_tokens=24, thinking=False)
    p2 = chat_stream(base, [{"role": "user", "content": SHARED + " Question B: how many clauses are listed?"}],
                     max_tokens=24, thinking=False)
    out["prefix_517_single_message"] = {
        "prompt1_tokens": p1["prompt_tokens"], "prompt2_tokens": p2["prompt_tokens"],
        "prompt2_cached_tokens": p2["cached"], "prompt1_ttft": p1["first_any"],
        "prompt2_ttft": p2["first_any"]}
    # (b) the same text as a system message: a structural boundary the engine can store.
    s1 = chat_stream(base, [{"role": "system", "content": SHARED},
                            {"role": "user", "content": "Question A: what status do nodes report?"}],
                     max_tokens=24, thinking=False)
    s2 = chat_stream(base, [{"role": "system", "content": SHARED},
                            {"role": "user", "content": "Question B: how many clauses are listed?"}],
                     max_tokens=24, thinking=False)
    out["prefix_system_message"] = {
        "prompt1_tokens": s1["prompt_tokens"], "prompt2_tokens": s2["prompt_tokens"],
        "prompt2_cached_tokens": s2["cached"], "prompt2_ttft": s2["first_any"]}
    # (c) the two-turn conversation of the live check.
    m1 = [{"role": "user", "content": "Remember this project code: ORION-42. Reply with OK."}]
    r1 = chat_stream(base, m1, max_tokens=16, thinking=False)
    r2 = chat_stream(base, m1 + [{"role": "assistant", "content": r1["content"]},
                                 {"role": "user", "content": "What was the project code?"}],
                     max_tokens=24, thinking=False)
    out["prefix_two_turn"] = {"turn1_answer": r1["content"], "turn2_answer": r2["content"],
                              "turn2_prompt_tokens": r2["prompt_tokens"],
                              "turn2_cached_tokens": r2["cached"], "turn2_ttft": r2["first_any"]}
    # (d) a shared document past the store's minimum, three questions in one message each.
    long_doc = "Archive: " + " ".join(
        f"Record {i}: the sensor at station {i % 97} logged {i * 7 % 1000} units." for i in range(260))
    q = [chat_stream(base, [{"role": "user", "content": long_doc + f" Question {k}: what did station {k} log?"}],
                     max_tokens=24, thinking=False) for k in (1, 2, 3)]
    out["prefix_long_document"] = {
        "prompt_tokens": [x["prompt_tokens"] for x in q],
        "cached_tokens": [x["cached"] for x in q],
        "ttft": [x["first_any"] for x in q]}
    # (e) a short request right after a long one.
    short = chat_stream(base, [{"role": "user", "content": "Reply with exactly OK."}],
                        max_tokens=16, thinking=False)
    out["short_after_long"] = {"answer": short["content"], "prompt_tokens": short["prompt_tokens"],
                               "cached_tokens": short["cached"], "first_token": short["first_any"],
                               "ok": "OK" in short["content"].upper()}

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out["stats_after"] = fetch_stats(base)
    with open(Path(out_dir) / "stats-after.json", "w") as f:
        f.write(json.dumps(out["stats_after"], indent=1, sort_keys=True) + "\n")
    del out["stats_after"]
    with open(Path(out_dir) / "functional.json", "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return out


def load_tasks_parser(path):
    """The parser task's prompt and grader, read from tasks.py without running it."""
    src = Path(path).read_text()
    tree = ast.parse(src)
    wanted = {"PARSER", "HIDDEN", "grade_parser"}
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in wanted for t in node.targets):
            chunks.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            chunks.append(ast.get_source_segment(src, node))
    env = {"re": re, "subprocess": __import__("subprocess"), "sys": sys, "tempfile": __import__("tempfile"),
           "os": os}
    exec("\n".join(chunks), env)
    return env["PARSER"], env["grade_parser"]


def run_parser(base, out_dir, tasks_py):
    prompt, grade = load_tasks_parser(tasks_py)
    r = chat_stream(base, [{"role": "user", "content": prompt}], max_tokens=8192, thinking=None)
    ok, note = grade(r["content"])
    out = {"max_tokens": 8192, "finish_reason": r["finish_reason"],
           "completion_tokens": r["completion_tokens"],
           "reasoning_tokens": (r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"),
           "first_token_s": r["first_any"], "first_visible_s": r["first_visible"], "wall_s": r["wall"],
           "chunks": r["chunks"], "sse_ok": r["sse_ok"], "done": r["done"],
           "grade_ok": ok, "grade_note": note,
           "content_chars": len(r["content"]), "reasoning_chars": len(r["reasoning"])}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "parser.json", "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    with open(Path(out_dir) / "parser-content.txt", "w") as f:
        f.write(r["content"])
    with open(Path(out_dir) / "parser-reasoning.txt", "w") as f:
        f.write(r["reasoning"])
    print(json.dumps(out, indent=1, sort_keys=True))
    return out


def run_parity(base, out_dir, mode, top_logprobs=20):
    """Captures each generated position's token and top-logprobs, for one server launch mode.

    Writes into <out>/<mode>/ so capturing plain, drafted and raw-head baselines into one --out
    directory never overwrites an earlier mode's files. Mode is a server launch property (the
    caller must start the private server with the matching flags); recorded in parity-meta.json.
    """
    if mode not in ("plain", "drafted", "adaptive", "raw-head"):
        raise ProbeError(f"unknown parity --mode {mode!r}; expected plain, drafted, adaptive or raw-head")
    mode_dir = Path(out_dir) / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    stats_before = fetch_stats(base)
    with open(mode_dir / "stats-before.json", "w") as f:
        f.write(json.dumps(stats_before, indent=1, sort_keys=True) + "\n")
    ids = {}
    summary = {}
    for name, prompt, think in PARITY:
        r = chat_stream(base, [{"role": "user", "content": prompt}], max_tokens=192, temp=0.0,
                        thinking=think, logprobs=True, top_logprobs=top_logprobs)
        rows = []
        for pos, (token, top) in enumerate(zip(r["tokens"], r["top"])):
            entries = []
            for t in top:
                key = bytes(t["id"]) if isinstance(t["id"], list) else str(t["id"]).encode()
                ids.setdefault(key, len(ids))
                entries.append({"id": ids[key], "logprob": t["logprob"]})
            rows.append({"position": pos, "history": f"{name}:{pos}", "token": token,
                         "top": entries})
        with open(mode_dir / f"parity-{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        with open(mode_dir / f"parity-{name}.txt", "w") as f:
            f.write(r["content"] + "\n--reasoning--\n" + r["reasoning"] + "\n")
        summary[name] = {"positions": len(rows), "completion_tokens": r["completion_tokens"],
                         "finish_reason": r["finish_reason"], "wall_s": r["wall"]}
        print(f"[{mode}] {name}: {len(rows)} positions, {r['completion_tokens']} tokens, "
              f"finish {r['finish_reason']}, wall {r['wall']}s")
    stats_after = fetch_stats(base)
    with open(mode_dir / "stats-after.json", "w") as f:
        f.write(json.dumps(stats_after, indent=1, sort_keys=True) + "\n")
    with open(mode_dir / "parity-ids.json", "w") as f:
        f.write(json.dumps({v: k.decode("utf-8", "replace") for k, v in ids.items()},
                           indent=1, sort_keys=True) + "\n")
    meta = {"mode": mode, "base": base, "top_logprobs": top_logprobs,
            "mode_source": "server launch flags (label recorded by --mode, not inferred)",
            "files": summary}
    with open(mode_dir / "parity-meta.json", "w") as f:
        f.write(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return meta


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:18080",
                    help="base URL of the integrator-owned private listener (never live :8080)")
    ap.add_argument("command", choices=["functional", "parser", "parity", "stats"])
    ap.add_argument("--out", required=True, help="output directory (never a legacy evidence dir)")
    ap.add_argument("--mode", default="plain",
                    choices=["plain", "drafted", "adaptive", "raw-head"],
                    help="parity mode label; server must be launched in the matching mode")
    ap.add_argument("--top-logprobs", type=int, default=20,
                    help="top_logprobs for parity logprobs capture (M4 supports 1..20)")
    ap.add_argument("--tasks", default="/home/matt/nemochonk-opt/hy41-ninfer-port-20261225/tasks.py")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.top_logprobs < 1 or a.top_logprobs > 20:
        ap.error(f"--top-logprobs must be in 1..20 (M4 kMaximumTokenLogprobs is 20), got {a.top_logprobs}")
    try:
        parse_base(a.base)
        if a.command == "functional":
            run_functional(a.base, a.out)
        elif a.command == "parser":
            run_parser(a.base, a.out, a.tasks)
        elif a.command == "stats":
            Path(a.out).mkdir(parents=True, exist_ok=True)
            doc = fetch_stats(a.base)
            with open(Path(a.out) / "stats.json", "w") as f:
                f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(f"wrote {Path(a.out) / 'stats.json'} (uptime {doc.get('uptime_seconds')})")
        else:
            run_parity(a.base, a.out, a.mode, a.top_logprobs)
    except ProbeError as err:
        print(f"PROBE FAILED: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
