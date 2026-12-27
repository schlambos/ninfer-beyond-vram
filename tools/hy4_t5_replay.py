#!/usr/bin/env python3
"""Flattens M4 section_a/diag/dfly7.jsonl into hy4_t5_replay's whitespace records.

Usage: hy4_t5_replay.py dfly7.jsonl > rounds.txt && hy4_t5_replay rounds.txt

Each JSON line holds one recorded DFly2.1 round: req, pos, nd (drafts verified), acc (accepted),
dfly_ms, ver_ms, per-draft conf/p1 (raw confidence head and top-1 probability) and per-layer
vmiss/fmiss means (identical across the round's entries). Rounds with fewer than seven drafts pad
conf/p1 with zeros; the replay reads only the first nd.
"""
import json
import sys


def main() -> int:
    src = open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin
    for line in src:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        conf = (r["conf"] + [0.0] * 7)[:7]
        p1 = (r["p1"] + [0.0] * 7)[:7]
        fields = [r["req"], r["pos"], r["nd"], r["acc"], r["dfly_ms"], r["ver_ms"],
                  r["vmiss"][0], r["fmiss"][0]] + conf + p1
        print(" ".join(str(x) for x in fields))
    return 0


if __name__ == "__main__":
    sys.exit(main())
