#!/usr/bin/env python3
"""First divergence between two per-layer dumps of the same run shape.

A dump directory holds one file per (tag, layer): `<tag>.<layer>.bin`, each a header
`u32 magic 'T6L', u32 layer, u32 rows, u32 cols, u32 kind` (kind 0 float32, 1 int32, 2 uint64)
followed by the data, row-major. The dumps come from the executor's layer dump
(integration patch `patch-t6-layer-dump.patch`), which copies the routed expert ids, their
weights, the MoE latent, the layer's hidden state and the head's input.

Integer dumps (ids, fixed sums) must be equal: a difference there is a routing or an
accumulation difference. Float dumps report the largest |d| and the largest ULP distance.

Usage: first_divergence.py REF_DIR CAND_DIR [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<4sIIII")
ORDER = ["exp_ids", "exp_wt", "moe_lat", "hidden", "head_in"]


def read(path):
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise SystemExit(f"{path}: no header")
    magic, layer, rows, cols, kind = HEADER.unpack_from(data, 0)
    if magic.rstrip(b"\0") != b"T6L":
        raise SystemExit(f"{path}: not a T6L dump")
    dtype = {0: "<f4", 1: "<i4", 2: "<u8"}[kind]
    body = np.frombuffer(data, dtype=dtype, count=rows * cols, offset=HEADER.size)
    if body.size != rows * cols:
        raise SystemExit(f"{path}: {rows}x{cols} does not fit the file")
    return {"layer": layer, "rows": rows, "cols": cols, "kind": kind, "data": body.reshape(rows, cols)}


def ulp_distance(a, b):
    """Largest ULP distance between two float32 arrays (NaN counts as different)."""
    ai = a.view(np.int32).astype(np.int64)
    bi = b.view(np.int32).astype(np.int64)
    ai = np.where(ai < 0, np.int64(-2147483648) - ai, ai)
    bi = np.where(bi < 0, np.int64(-2147483648) - bi, bi)
    return int(np.max(np.abs(ai - bi))) if a.size else 0


def index(directory):
    out = {}
    for path in sorted(Path(directory).glob("*.bin")):
        tag, _, layer = path.stem.rpartition(".")
        out[(tag, int(layer))] = path
    return out


def compare(ref_dir, cand_dir):
    ref, cand = index(ref_dir), index(cand_dir)
    keys = sorted(set(ref) | set(cand), key=lambda k: (k[1], ORDER.index(k[0]) if k[0] in ORDER else 99,
                                                        k[0]))
    first = None
    per = []
    for key in keys:
        tag, layer = key
        if key not in ref or key not in cand:
            per.append({"tag": tag, "layer": layer, "status": "missing on one side"})
            continue
        a, b = read(ref[key]), read(cand[key])
        if (a["rows"], a["cols"]) != (b["rows"], b["cols"]):
            per.append({"tag": tag, "layer": layer, "status": "different shape"})
            continue
        if a["kind"] != b["kind"]:
            per.append({"tag": tag, "layer": layer, "status": "different kind"})
            continue
        same = a["data"] == b["data"]
        rows_differ = np.nonzero(~np.all(same, axis=1))[0]
        entry = {"tag": tag, "layer": layer, "rows": int(a["rows"]), "cols": int(a["cols"]),
                 "kind": int(a["kind"]), "rows_differing": int(rows_differ.size)}
        if rows_differ.size:
            row = int(rows_differ[0])
            entry["first_row"] = row
            if a["kind"] == 0:
                entry["max_abs"] = float(np.max(np.abs(a["data"].astype(np.float64)
                                                       - b["data"].astype(np.float64))))
                entry["max_ulp"] = ulp_distance(a["data"].astype(np.float32),
                                                b["data"].astype(np.float32))
            else:
                entry["first_column"] = int(np.nonzero(~same[row])[0][0])
        per.append(entry)
        if rows_differ.size and first is None:
            first = entry
    return {"reference": str(ref_dir), "candidate": str(cand_dir), "first_divergence": first,
            "tensors": per,
            "exact": all(e.get("rows_differing", 0) == 0 and e.get("status") is None for e in per)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = compare(a.reference, a.candidate)
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.json:
        Path(a.json).write_text(text + "\n")
    print(text)
    return 0 if out["exact"] else 2


if __name__ == "__main__":
    sys.exit(main())
