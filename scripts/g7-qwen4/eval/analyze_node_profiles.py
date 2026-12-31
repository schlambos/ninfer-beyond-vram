#!/usr/bin/env python3
"""Attribute replayed Qwen4 head kernels in G7 Nsight node-mode SQLite profiles.

The Q6_K target head is identified by its unique 248,320-row launch geometry. Legacy
Q5_K/Q6_K gathered calls are the proposal-row path. Proxy calls have unique q6k_*
names. Whole-profile and post-frontend.prepare generation totals are reported separately.
This is GPU-kernel attribution, not a whole-head wall-time measurement: host launch time
and memsets without head-specific markers are not included.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3

VEC = re.compile(
    r"vec::kernel<\(ggml_type\)(\d+), \(int\)(\d+), \(bool\)(\d+), "
    r"\(int\)(\d+), \(bool\)(\d+), \(int\)(\d+).*, "
    r"\(bool\)(\d+), \(int\)(\d+), \(bool\)(\d+)>"
)
STAGED = re.compile(
    r"vec::staged_kernel<\(ggml_type\)(\d+), \(int\)(\d+), "
    r"\(int\)(\d+), \(int\)(\d+), \(int\)(\d+)>"
)
TARGET_ROWS = 248320


def row(name, grid_x, count, total_ns, mean_ns, timing, **extra):
    result = {
        "kernel": name,
        "grid_x": grid_x,
        "calls": count,
        "total_ms": total_ns / 1e6,
        "mean_us": mean_ns / 1e3,
    }
    result.update(timing)
    result.update(extra)
    return result


def total(rows):
    generation_calls = sum(item["generation_calls"] for item in rows)
    generation_ms = sum(item["generation_total_ms"] for item in rows)
    return {
        "calls": sum(item["calls"] for item in rows),
        "total_ms": sum(item["total_ms"] for item in rows),
        "generation_calls": generation_calls,
        "generation_total_ms": generation_ms,
        "generation_mean_us": generation_ms * 1e3 / generation_calls if generation_calls else None,
    }


def analyze(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    markers = db.execute(
        "select e.end from NVTX_EVENTS e join StringIds s on s.id=e.textId "
        "where s.value='frontend.prepare' order by e.end").fetchall()
    if len(markers) != 1:
        raise ValueError(f"{path}: expected one frontend.prepare marker, got {len(markers)}")
    generation_start = markers[0][0]
    generation_end = db.execute("select max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    query = """
        select s.value, k.gridX, count(*), sum(k.end-k.start), avg(k.end-k.start),
               sum(case when k.start >= ? then 1 else 0 end),
               sum(case when k.start >= ? then k.end-k.start else 0 end),
               min(k.start), max(k.end)
        from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on s.id=k.demangledName
        where s.value like '%q6k%'
           or s.value like '%quantize_bf16_q8_1_kernel%'
           or s.value like '%vec::kernel<(ggml_type)13%'
           or s.value like '%vec::kernel<(ggml_type)14%'
           or s.value like '%vec::staged_kernel<(ggml_type)14%'
        group by s.value, k.gridX
    """
    groups = defaultdict(list)
    for name, grid_x, count, total_ns, mean_ns, generation_calls, generation_total_ns, first_start, last_end in db.execute(
            query, (generation_start, generation_start)):
        generation_ms = generation_total_ns / 1e6
        timing = {
            "generation_calls": generation_calls,
            "generation_total_ms": generation_ms,
            "generation_mean_us": generation_ms * 1e3 / generation_calls if generation_calls else None,
            "first_start_ns": first_start,
            "last_end_ns": last_end,
        }
        proxy = "q6k_" in name or "quantize_bf16_q8_1_kernel" in name
        if proxy:
            kind = "proxy_startup_pack" if "pack_q6k_proxy" in name else "proxy_runtime"
            groups[kind].append(row(name, grid_x, count, total_ns, mean_ns, timing))
            continue
        match = STAGED.search(name)
        if match:
            qtype, columns, ks, rows_per_warp, warps = map(int, match.groups())
            per_block = rows_per_warp * warps
            expected_grid = (TARGET_ROWS + per_block - 1) // per_block
            if qtype == 14 and grid_x == expected_grid and grid_x in (124160, 15520):
                groups["q6k_target_full"].append(row(
                    name, grid_x, count, total_ns, mean_ns, timing,
                    columns=columns, ks=ks, rows_per_warp=rows_per_warp,
                    warps=warps, expected_target_grid=expected_grid,
                ))
            continue
        match = VEC.search(name)
        if not match:
            continue
        qtype, columns, fused, ks, cooperative, rows_per_block, wide, warps, gather = \
            map(int, match.groups())
        extra = {
            "columns": columns, "fused": bool(fused), "ks": ks,
            "cooperative": bool(cooperative), "rows_per_block": rows_per_block,
            "wide": bool(wide), "warps": warps, "gathered": bool(gather),
        }
        if qtype == 13 and not fused and not gather:
            groups["q5k_ungathered_vec"].append(row(
                name, grid_x, count, total_ns, mean_ns, timing, **extra))
        elif gather:
            groups[f"q{5 if qtype == 13 else 6}k_gathered_vec"].append(row(
                name, grid_x, count, total_ns, mean_ns, timing, **extra))
    result = {
        "sqlite": str(path),
        "generation_start_ns": generation_start,
        "generation_end_ns": generation_end,
        "generation_wall_ms": (generation_end - generation_start) / 1e6,
        "groups": {},
    }
    for kind, rows in sorted(groups.items()):
        rows.sort(key=lambda item: (item["kernel"], item["grid_x"]))
        result["groups"][kind] = {"total": total(rows), "rows": rows}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    report = {
        "method": {
            "scope": "replayed GPU kernels only; whole-profile and post-frontend.prepare generation totals; excludes host launch time and unattributed memsets",
            "generation_marker": "single frontend.prepare NVTX range; generation starts at its end and ends at the last kernel",
            "target_rows": TARGET_ROWS,
            "q6k_target_rule": "staged Q6_K grid equals ceil(248320/(rows_per_warp*warps)); unique grids 124160 and 15520",
            "q5k_ungathered_rule": "all non-fused, ungathered legacy Q5_K vec calls in the incumbent trace; inspect raw rows before reuse on another workload",
            "gathered_rule": "legacy gathered Q5_K/Q6_K vec calls, used by proposal rows read from the target head",
        },
        "profiles": {},
    }
    for tag in args.tags:
        report["profiles"][tag] = analyze(args.profiles / tag / "profile.sqlite")
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for tag, profile in report["profiles"].items():
        print(tag)
        for kind, group in profile["groups"].items():
            print(" ", kind, group["total"])


if __name__ == "__main__":
    main()
