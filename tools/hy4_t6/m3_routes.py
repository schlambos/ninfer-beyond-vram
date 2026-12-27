#!/usr/bin/env python3
"""The Milestone 3 route dump (route_replay/routes.bin): what it holds and what it cannot say.

Each call is `u16 layer, u16 width, u16 prompting, u16 routes` followed by `routes` pairs of
`u16 expert, u16 count`. There is no header, no step record and no footer, so a truncated dump is
indistinguishable from a complete one, and the phase of every call is whatever the third field
says: it is zero in every call of the shipped dump, so the prompt tails a later report named were
inferred from widths, not recorded.

Usage: m3_routes.py FILE [--layers 41] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter

HEAD = struct.Struct("<HHHH")
PAIR = struct.Struct("<HH")


def read(path, layers=41):
    data = open(path, "rb").read()
    pos = 0
    calls = []
    while pos + HEAD.size <= len(data):
        li, width, prompting, routes = HEAD.unpack_from(data, pos)
        pos += HEAD.size
        if pos + routes * PAIR.size > len(data):
            raise SystemExit(f"call {len(calls)}: {routes} routes do not fit in the file: "
                             "the dump is truncated")
        recs = [PAIR.unpack_from(data, pos + i * PAIR.size) for i in range(routes)]
        pos += routes * PAIR.size
        calls.append({"layer": li, "width": width, "prompting": prompting, "routes": routes,
                      "pairs": sum(c for _, c in recs),
                      "distinct": len({e for e, _ in recs})})
    trailing = len(data) - pos
    groups = len(calls) // layers
    return {"calls": calls, "trailing_bytes": trailing, "layers": layers, "groups": groups,
            "whole_groups": len(calls) % layers == 0}


def audit(path, layers=41):
    r = read(path, layers)
    calls = r["calls"]
    prompting = Counter(c["prompting"] for c in calls)
    widths = Counter(c["width"] for c in calls)
    per_group_width = Counter()
    for g in range(r["groups"]):
        block = calls[g * layers:(g + 1) * layers]
        if len({c["width"] for c in block}) == 1:
            per_group_width[block[0]["width"]] += 1
        else:
            per_group_width["mixed"] += 1
    layer_order_ok = all(c["layer"] == i % layers for i, c in enumerate(calls))
    return {
        "file": path,
        "calls": len(calls),
        "groups_of_layers": r["groups"],
        "whole_groups": r["whole_groups"],
        "layers_in_order": layer_order_ok,
        "trailing_bytes": r["trailing_bytes"],
        "distinct_per_call_requests": sum(c["routes"] for c in calls),
        "pairs": sum(c["pairs"] for c in calls),
        "prompting_field_values": {str(k): v for k, v in sorted(prompting.items())},
        "prompting_tagged_calls": sum(v for k, v in prompting.items() if k),
        "call_widths": {str(k): v for k, v in sorted(widths.items(), key=lambda kv: -kv[1])[:12]},
        "group_widths": {str(k): v for k, v in sorted(per_group_width.items(),
                                                      key=lambda kv: (str(kv[0]) == "mixed", -kv[1]))},
        "phase": "untagged: the prompting field is 0 in every call, so no call says whether it "
                 "belongs to a prompt, a prompt tail or a decode round",
        "completeness": "no header or footer: a truncated dump reads as a shorter complete one",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--layers", type=int, default=41)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = audit(a.file, a.layers)
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
