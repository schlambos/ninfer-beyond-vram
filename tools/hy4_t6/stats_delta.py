#!/usr/bin/env python3
"""Interval arithmetic over two NInfer /stats snapshots, with the conservation checks.

An interval is a pair of snapshots of one server process. The tool refuses to report a delta
whose baseline is missing and refuses snapshots of different processes (uptime going backwards),
so a suite's delta is never compared with a server's lifetime total.

Usage:
  stats_delta.py --before A.json --after B.json [--init I.json] [--label NAME] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

# Monotonic counters of /stats (every one only grows). Gauges are reported as they stand.
COUNTERS = {
    "counters.committed_decode_tokens": "committed decode tokens",
    "counters.computed_prefill_tokens": "computed prefill tokens",
    "counters.decode_rounds": "decode rounds",
    "counters.decode_row_rounds": "decode row rounds",
    "counters.reused_prompt_tokens": "reused prompt tokens",
    "counters.shared_prefill_passes": "shared prefill passes",
    "experts.routes": "routed pairs",
    "experts.hits": "pairs served from a device slot",
    "experts.cpu_routes": "pairs computed by the CPU",
    "experts.admitted": "experts admitted to the device",
    "experts.transferred_bytes": "demand H2D payload bytes",
    "experts.miss_read_bytes": "demand drive read bytes",
    "experts.cache_read_bytes": "bytes read for resident experts",
    "experts.ram_miss_count": "misses served from host RAM",
    "experts.file_miss_count": "misses read from drives",
    "experts.prefetched_layers": "prefetched layers",
    "experts.ahead_asked": "wide bank fills asked",
    "experts.ahead_completed": "wide bank fills completed",
    "experts.bank_wait_ns": "eager host wait ns (graph replay reports none)",
    "experts.serve_ns": "delivery serve ns",
    "experts.post_ns": "delivery post ns",
    "experts.fxs_swaps": "FXS swaps",
    "experts.fxs_d2h_bytes": "FXS D2H bytes",
    "experts.lookahead.gpu_issued": "lookahead GPU prefetches issued",
    "experts.lookahead.gpu_hits": "lookahead GPU prefetches used",
    "experts.lookahead.nvme_issued": "lookahead drive reads issued",
    "experts.lookahead.nvme_hits": "lookahead drive reads joined (ready)",
    "experts.lookahead.nvme_inflight_hits": "lookahead drive reads joined (in flight)",
    "experts.misses": "distinct experts that missed",
    "experts.evictions": "evictions",
    "experts.bank_reuses": "misses a layer bank already held",
    "experts.submitted_read_bytes": "submitted read bytes (demand and prefetch)",
    "experts.promoted_bytes": "device-to-device promotion bytes",
    # Nullable M5 T6 counters (load_report.cpp serializes null when unmeasured; graph_wait is a
    # null object until actual device wait stamps exist). Never treated as measured zero.
    "experts.lookahead.gpu_copied_bytes": "lookahead GPU prefetch H2D bytes",
    "experts.lookahead.nvme_read_bytes": "lookahead NVMe read bytes (completed)",
    "experts.graph_wait.device_ns": "graph device wait ns (device stamps)",
    "experts.graph_wait.samples": "graph device wait samples",
    "experts.graph_wait.lost": "graph device wait stamps lost",
}

# Paths that may legitimately be JSON null (unmeasured mechanism or M4 baseline).
NULLABLE_PATHS = (
    "experts.lookahead.gpu_copied_bytes",
    "experts.lookahead.nvme_read_bytes",
    "experts.graph_wait.device_ns",
    "experts.graph_wait.samples",
    "experts.graph_wait.lost",
)


def get(doc, path):
    node = doc
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def identity(doc):
    return (get(doc, "model.name") or get(doc, "model.id") or get(doc, "object.model"),
            get(doc, "uptime_seconds"))


def delta(before, after, path):
    a, b = get(before, path), get(after, path)
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or isinstance(a, bool) or isinstance(b, bool):
        return None
    return b - a


def interval(before, after, label):
    out = {"label": label, "counters": {}, "derived": {}, "checks": []}
    up_a, up_b = get(before, "uptime_seconds"), get(after, "uptime_seconds")
    if up_a is None or up_b is None:
        raise SystemExit("a snapshot has no uptime_seconds: it is not a /stats document")
    if up_b < up_a:
        raise SystemExit(f"{label}: uptime went backwards ({up_a} -> {up_b}): the snapshots are "
                         "not of one server process")
    out["seconds"] = up_b - up_a
    unmeasured = []
    for path, name in COUNTERS.items():
        d = delta(before, after, path)
        if d is None:
            if path in NULLABLE_PATHS or get(before, path) is None or get(after, path) is None:
                if path in NULLABLE_PATHS:
                    unmeasured.append(path)
            continue
        if d < 0:
            raise SystemExit(f"{label}: {name} fell by {-d}: the snapshots are not of one process")
        out["counters"][name] = d
    c = out["counters"]
    tokens = c.get("committed decode tokens", 0)
    rounds = c.get("decode rounds", 0)
    h2d = c.get("demand H2D payload bytes", 0)
    ssd = c.get("demand drive read bytes", 0)
    out["derived"] = {
        "tokens_per_round": (tokens / rounds) if rounds else None,
        "demand_h2d_GB": h2d / 1e9,
        "demand_drive_GB": ssd / 1e9,
        "demand_h2d_MB_per_token": (h2d / 1e6 / tokens) if tokens else None,
        "demand_drive_MB_per_token": (ssd / 1e6 / tokens) if tokens else None,
        "eager_bank_wait_s": c.get("eager host wait ns (graph replay reports none)", 0) / 1e9,
        "serve_s": c.get("delivery serve ns", 0) / 1e9,
        # Explicitly null (not zero) when unmeasured in either snapshot.
        "graph_device_wait_s": (c.get("graph device wait ns (device stamps)") / 1e9)
                               if "graph device wait ns (device stamps)" in c else None,
        "graph_wait_samples": c.get("graph device wait samples"),
        "graph_wait_lost": c.get("graph device wait stamps lost"),
        "lookahead_gpu_h2d_GB": (c.get("lookahead GPU prefetch H2D bytes") / 1e9)
                                if "lookahead GPU prefetch H2D bytes" in c else None,
        "lookahead_nvme_read_GB": (c.get("lookahead NVMe read bytes (completed)") / 1e9)
                                  if "lookahead NVMe read bytes (completed)" in c else None,
    }
    out["unmeasured_nullable"] = sorted(unmeasured)
    la_gpu_i = c.get("lookahead GPU prefetches issued")
    la_gpu_h = c.get("lookahead GPU prefetches used")
    if la_gpu_i:
        out["derived"]["lookahead_gpu_precision"] = la_gpu_h / la_gpu_i
    la_nv_i = c.get("lookahead drive reads issued")
    if la_nv_i:
        out["derived"]["lookahead_nvme_precision"] = (
            c.get("lookahead drive reads joined (ready)", 0)
            + c.get("lookahead drive reads joined (in flight)", 0)) / la_nv_i
    checks = out["checks"]
    routes, hits = c.get("routed pairs"), c.get("pairs served from a device slot")
    if routes is not None and hits is not None:
        checks.append({"check": "device hits <= routed pairs", "ok": hits <= routes,
                       "hits": hits, "routes": routes})
    read = c.get("submitted read bytes (demand and prefetch)")
    if read is not None:
        parts = (c.get("bytes read for resident experts", 0)
                 + c.get("demand drive read bytes", 0))
        checks.append({"check": "resident reads + demand drive reads <= submitted reads",
                       "ok": parts <= read, "parts": parts, "submitted": read})
    if la_gpu_i is not None and la_gpu_h is not None:
        checks.append({"check": "lookahead GPU uses <= issues", "ok": la_gpu_h <= la_gpu_i,
                       "used": la_gpu_h, "issued": la_gpu_i})

    # Lookahead byte accounting cross-checks (T6 patch semantics):
    # - la_gpu_copied_bytes is submitted H2D bytes from poll_gpu_lookahead() staged together with
    #   la_gpu_issued on the worker thread and exchanged into delta at the same serve() boundary:
    #   issued experts and staged bytes therefore move together (both zero or both positive).
    la_gpu_bytes = c.get("lookahead GPU prefetch H2D bytes")
    if la_gpu_i is not None and la_gpu_bytes is not None:
        out["derived"]["lookahead_gpu_bytes_per_issued"] = (
            la_gpu_bytes / la_gpu_i) if la_gpu_i else None
        checks.append({"check": "lookahead GPU bytes > 0 iff GPU prefetches issued",
                       "ok": (la_gpu_i == 0) == (la_gpu_bytes == 0) and la_gpu_bytes >= 0,
                       "issued": la_gpu_i, "bytes": la_gpu_bytes})
    # - la_nvme_read_bytes counts completed validated payload bytes in result_cb while
    #   la_nvme_issued counts experts at submission on the prefetch thread: async reads cross
    #   interval boundaries, so only non-negativity and bytes-per-completed-ratio are reported
    #   (never asserted equal within an arbitrary interval).
    la_nv_bytes = c.get("lookahead NVMe read bytes (completed)")
    if la_nv_bytes is not None:
        checks.append({"check": "lookahead NVMe completed bytes non-negative", "ok": la_nv_bytes >= 0,
                       "bytes": la_nv_bytes})
        if la_nv_i:
            out["derived"]["lookahead_nvme_bytes_per_issued"] = la_nv_bytes / la_nv_i
    # graph_wait loss flag reported explicitly (never hidden): integrator asserts loss-free device
    # waits on its replay checks.
    lost = c.get("graph device wait stamps lost")
    out["derived"]["graph_wait_loss_free"] = (lost == 0) if lost is not None else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--init")
    ap.add_argument("--label", default="interval")
    ap.add_argument("--json")
    a = ap.parse_args()
    def load(p):
        with open(p) as stream:
            return json.load(stream)
    before, after = load(a.before), load(a.after)
    result = {"interval": interval(before, after, a.label)}
    if a.init:
        init = load(a.init)
        # What the process did before the interval: reported, never subtracted from the interval.
        result["before_interval"] = interval(init, before, "init..before (not the interval)")
        lifetime = interval(init, after, "init..after (lifetime, not the interval)")
        result["lifetime"] = lifetime
        for key in ("demand_h2d_GB", "demand_drive_GB"):
            iv = result["interval"]["derived"].get(key)
            lt = lifetime["derived"].get(key)
            if iv is not None and lt is not None and lt:
                result["interval"]["derived"][key + "_of_lifetime"] = iv / lt
    text = json.dumps(result, indent=1, sort_keys=True)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    print(text)
    bad = [c for c in result["interval"]["checks"] if not c["ok"]]
    if bad:
        print("FAILED CHECKS: " + json.dumps(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
