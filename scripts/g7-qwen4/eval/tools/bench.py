#!/usr/bin/env python3
"""Raon baseline decode benchmark runner. Sends fixed request files (identical prompt + fixed max_tokens) one at a time
to a running ninfer-serve, records per-chunk SSE timing, usage, /stats before/after, journal lines (req#N done with
DFlash2 acceptance) and phase-boundary events for the box sampler. The sampler/turbostat/perf run separately.
usage: bench.py --port 8080 --reqdir DIR --outdir DIR --plan 'a,b;a,b;a' [--unit ninfer-raon.service]"""
import argparse, http.client, json, os, re, subprocess, sys, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--reqdir", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--plan", required=True, help="rounds separated by ';', workload names separated by ','")
ap.add_argument("--unit", default="", help="optional systemd unit for journal capture")
ap.add_argument("--server-log", type=Path, help="standalone server log to copy instead of journalctl")
ap.add_argument("--idle-before", type=float, default=20.0)
ap.add_argument("--idle-after", type=float, default=20.0)
ap.add_argument("--gap", type=float, default=4.0, help="seconds idle between requests")
ap.add_argument("--min-avail-mib", type=int, default=1200)
ap.add_argument("--max-swap-mib", type=int, default=3600)
a = ap.parse_args()
out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
events = open(out / "events.jsonl", "a", buffering=1)
results = open(out / "results.jsonl", "a", buffering=1)
abort = threading.Event()
current = {"conn": None}


def ev(kind, **kw):
    events.write(json.dumps({"ev": kind, "t": time.time(), **kw}) + "\n")


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0]) // 1024
    return m


def guard():
    while not abort.is_set():
        m = meminfo()
        if m["MemAvailable"] < a.min_avail_mib or (m["SwapTotal"] - m["SwapFree"]) > a.max_swap_mib:
            ev("guard_abort", mem_avail_mib=m["MemAvailable"], swap_used_mib=m["SwapTotal"] - m["SwapFree"])
            abort.set()
            c = current["conn"]
            if c:
                try:
                    c.close()
                except Exception:
                    pass
            return
        time.sleep(1.0)


threading.Thread(target=guard, daemon=True).start()


def get_json(path, timeout=15):
    c = http.client.HTTPConnection(a.host, a.port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    d = r.read()
    c.close()
    return json.loads(d)


def flat(d, p=""):
    o = {}
    if isinstance(d, dict):
        for k, v in d.items():
            o.update(flat(v, p + "." + k if p else k))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        o[p] = d
    return o


def delta(b, e):
    fb, fe = flat(b), flat(e)
    return {k: round(fe[k] - fb.get(k, 0), 6) for k in fe if fe[k] != fb.get(k, 0)}


def run_request(name, rnd, rep, body):
    st0 = get_json("/stats")
    m0 = meminfo()
    ev("req_start", name=name, round=rnd, rep=rep)
    data = json.dumps(body).encode()
    conn = http.client.HTTPConnection(a.host, a.port, timeout=3000)
    current["conn"] = conn
    t_post = time.time()
    conn.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    chunks = []  # [t_rel_s, kind(0=reasoning,1=content), nchars]
    usage = {}
    finish = None
    t_first = t_first_content = t_last = None
    status = resp.status
    try:
        while True:
            line = resp.readline()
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
            c0 = ch[0]
            if c0.get("finish_reason"):
                finish = c0["finish_reason"]
            dl = c0.get("delta") or {}
            rc = dl.get("reasoning_content") or ""
            ct = dl.get("content") or ""
            if rc or ct:
                if t_first is None:
                    t_first = now
                if ct and t_first_content is None:
                    t_first_content = now
                t_last = now
                chunks.append([round(now - t_post, 4), 1 if ct else 0, len(rc) + len(ct)])
    except Exception as e:
        ev("req_error", name=name, err=repr(e))
        status = f"error:{e!r}"
    t_end = time.time()
    current["conn"] = None
    try:
        conn.close()
    except Exception:
        pass
    ev("req_end", name=name, round=rnd, rep=rep, t_post=t_post, t_first=t_first, t_first_content=t_first_content, t_last=t_last)
    time.sleep(0.5)
    st1 = get_json("/stats")
    m1 = meminfo()
    ct_ = usage.get("completion_tokens", 0)
    pt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (t_first - t_post) if t_first else None
    dec_time = (t_last - t_first) if (t_first and t_last and t_last > t_first) else None
    r = {
        "name": name, "round": rnd, "rep": rep, "status": status, "finish_reason": finish, "usage": usage,
        "prompt_tokens": pt, "completion_tokens": ct_, "cached_tokens": cached,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "t_post": t_post, "t_first": t_first, "t_first_content": t_first_content, "t_last": t_last, "t_end": t_end,
        "ttft_s": ttft, "ttft_visible_s": (t_first_content - t_post) if t_first_content else None,
        "wall_s": t_end - t_post, "decode_window_s": dec_time,
        "decode_tok_s": ((ct_ - 1) / dec_time) if dec_time and ct_ > 1 else None,
        "n_chunks": len(chunks), "chunks": chunks,
        "stats_before": st0, "stats_after": st1, "stats_delta": delta(st0, st1),
        "mem_before_mib": {k: m0[k] for k in ("MemAvailable", "SwapFree")}, "mem_after_mib": {k: m1[k] for k in ("MemAvailable", "SwapFree")},
        "max_tokens": body.get("max_tokens"),
    }
    results.write(json.dumps(r) + "\n")
    short = {k: r[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason", "ttft_s", "decode_tok_s")}
    print(f"[{time.strftime('%H:%M:%S')}] r{rnd} {name} rep{rep}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in short.items()}, flush=True)
    return r


cursor = None
if a.unit:
    cur = subprocess.run(["journalctl", "-u", a.unit, "-n", "0", "--show-cursor", "-o", "cat", "--no-pager"], capture_output=True, text=True).stdout
    cursor = re.search(r"cursor: (\S+)", cur).group(1)
ev("session_start", plan=a.plan, host=a.host, port=a.port, cursor=cursor)
print("plan:", a.plan, flush=True)
time.sleep(a.idle_before)
ev("idle_before_end")
try:
    for rnd, rtxt in enumerate(a.plan.split(";"), 1):
        for name in [x for x in rtxt.split(",") if x]:
            if abort.is_set():
                break
            body = json.loads((Path(a.reqdir) / f"{name}.json").read_text())
            # rep index = how many times this workload has already been run in this session
            rep = sum(1 for _ in open(out / "results.jsonl") if json.loads(_)["name"] == name) + 1
            run_request(name, rnd, rep, body)
            time.sleep(a.gap)
        if abort.is_set():
            break
    time.sleep(a.idle_after)
finally:
    ev("session_end", aborted=abort.is_set())
    if a.unit:
        jr = subprocess.run(["journalctl", "-u", a.unit, "--after-cursor", cursor, "-o", "short-iso-precise", "--no-pager"], capture_output=True, text=True).stdout
    elif a.server_log:
        jr = a.server_log.read_text()
    else:
        jr = ""
    (out / "journal.txt").write_text(jr)
    abort.set()
