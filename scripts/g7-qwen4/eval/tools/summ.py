#!/usr/bin/env python3
"""Summarize a qbench run directory.

usage: summ.py RUNDIR [RUNDIR...]
"""
import json
import sys
from pathlib import Path


def flat(d, p=""):
    o = {}
    if isinstance(d, dict):
        for k, v in d.items():
            o.update(flat(v, p + "." + k if p else k))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        o[p] = d
    return o


for rd in sys.argv[1:]:
    rd = Path(rd)
    tag = rd.name
    rows = []
    f = rd / "bench" / "results.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    print("=" * 78)
    print("TAG", tag)
    flags = rd / "flags.txt"
    if flags.exists():
        print(flags.read_text().strip()[:400])
    st = rd / "startup.txt"
    if st.exists():
        for line in st.read_text().splitlines():
            print("  |", line.strip()[:200])
    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    tot = []
    for name, rs in by.items():
        ds = [r["decode_tok_s"] for r in rs if r["decode_tok_s"]]
        ts = [r["ttft_s"] for r in rs if r["ttft_s"]]
        shas = sorted(set(r["text_sha"] for r in rs))
        if ds:
            tot.append(sum(ds) / len(ds))
        print("  %-18s n=%d dec=%s ttft=%s sha=%s" % (
            name, len(rs),
            " ".join("%.2f" % d for d in ds),
            " ".join("%.2f" % t for t in ts),
            ",".join(shas)))
    if tot:
        print("  MEAN-DECODE %.2f" % (sum(tot) / len(tot)))
    a = rd / "stats_start.json"
    b = rd / "stats_end.json"
    if a.exists() and b.exists():
        fa, fb = flat(json.loads(a.read_text())), flat(json.loads(b.read_text()))
        keys = ["experts.slots", "experts.hits", "experts.miss_requests",
                "experts.cpu_routes", "experts.routes", "experts.demand_bytes",
                "experts.round_bytes", "experts.miss_service_ns",
                "counters.decode_rounds", "counters.committed_decode_tokens",
                "speculative.rounds", "speculative.drafted_tokens",
                "speculative.accepted_tokens", "ngram_table.stalls",
                "ngram_table.stall_seconds"]
        print("  --- stats delta")
        for k in keys:
            d = fb.get(k, 0) - fa.get(k, 0)
            print("    %-38s %+16.4g   (start %s end %s)" % (k, d, fa.get(k), fb.get(k)))
        dr = fb.get("counters.decode_rounds", 0) - fa.get("counters.decode_rounds", 0)
        if dr:
            print("    miss_service_ms_per_round  %.2f" % (
                (fb.get("experts.miss_service_ns", 0) - fa.get("experts.miss_service_ns", 0)) / 1e6 / dr))
            print("    demand_MB_per_round        %.2f" % (
                (fb.get("experts.demand_bytes", 0) - fa.get("experts.demand_bytes", 0)) / 1e6 / dr))
            print("    misses_per_round           %.2f" % (
                (fb.get("experts.miss_requests", 0) - fa.get("experts.miss_requests", 0)) / dr))
            print("    cpu_routes_per_round       %.2f" % (
                (fb.get("experts.cpu_routes", 0) - fa.get("experts.cpu_routes", 0)) / dr))
            print("    hits_per_round             %.2f" % (
                (fb.get("experts.hits", 0) - fa.get("experts.hits", 0)) / dr))
        sr = fb.get("speculative.rounds", 0) - fa.get("speculative.rounds", 0)
        if sr:
            print("    tokens_per_spec_round      %.3f" % (
                (fb.get("counters.committed_decode_tokens", 0) - fa.get("counters.committed_decode_tokens", 0)) / sr))
            print("    accept_rate                %.3f" % (
                (fb.get("speculative.accepted_tokens", 0) - fa.get("speculative.accepted_tokens", 0)) /
                max(1, fb.get("speculative.drafted_tokens", 0) - fa.get("speculative.drafted_tokens", 0))))
    for g in ("gpu_start.txt", "gpu_end.txt"):
        p = rd / g
        if p.exists():
            print("  %s %s" % (g, p.read_text().strip().replace("\n", " | ")))
