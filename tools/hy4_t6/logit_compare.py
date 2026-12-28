#!/usr/bin/env python3
"""Compare two logit captures of the same token history.

Full vocabulary (NLG1 dumps written by the shadow probe): for every matched row the tool reports
bit equality of the raw float32 logits, the largest |dlogit|, both argmaxes, the top-two margin on
each side and KL(reference || candidate) over the whole row, with the summary statistics of
Radiance's kld.cpp (mean, median, p90/p99/p99.9/p99.99, max, top-1 agreement, quantiles by linear
interpolation between order statistics). Bit equality is the exactness criterion; the KL is a
diagnostic and never a waiver.

Sparse (the server's top-K log-probabilities): both rows are coarsened to the reference's head and
one tail bucket and the KL is taken over that coarsening (Radiance's score_row_top). The report
says "coarsened" and never "exact".

Rows are matched by (request, position, history hash). Two rows with different history hashes, or
different widths, are not compared: the tool stops and says so.

Usage:
  logit_compare.py full REF.nlg CAND.nlg [--allow-width-diff] [--json OUT]
  logit_compare.py sparse REF.jsonl CAND.jsonl [--top 20] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys

import numpy as np

MAGIC = b"NLG1"
HEADER = struct.Struct("<4sIIII")   # magic, rows, vocab, flags, reserved
ROW = struct.Struct("<IIIIiiI")      # request, position, width, column, fed, next, history hash


def read_nlg(path):
    """Yields (meta, logits float32) per row; a short file is an error, never a shorter capture."""
    try:
        f = open(path, "rb")
    except OSError as err:
        raise SystemExit(f"{path}: cannot open logit capture ({err})")
    with f:
        head = f.read(HEADER.size)
        if len(head) != HEADER.size:
            raise SystemExit(f"{path}: no header")
        magic, rows, vocab, _, _ = HEADER.unpack(head)
        if magic != MAGIC:
            raise SystemExit(f"{path}: not an NLG1 dump")
        row_bytes = ROW.size + 4 * vocab
        for i in range(rows):
            buf = f.read(row_bytes)
            if len(buf) != row_bytes:
                raise SystemExit(f"{path}: row {i} of {rows} is cut short")
            meta = ROW.unpack_from(buf, 0)
            logits = np.frombuffer(buf, dtype="<f4", count=vocab, offset=ROW.size)
            yield ({"request": meta[0], "position": meta[1], "width": meta[2], "column": meta[3],
                    "fed": meta[4], "next": meta[5], "history": meta[6]}, logits)
        if f.read(1):
            raise SystemExit(f"{path}: trailing bytes after the last row")


def log_softmax(logits):
    x = logits.astype(np.float64)
    m = float(np.max(x))
    shifted = x - m
    s = float(np.sum(np.exp(shifted)))
    return shifted - math.log(s), m + math.log(s)


def kl_full(ref_logits, cand_logits):
    """KL(P || Q) over the whole row, P renormalised as Radiance's score_row does."""
    lp, lse_p = log_softmax(ref_logits)
    lq, lse_q = log_softmax(cand_logits)
    p = np.exp(lp)
    s = float(np.sum(p))
    a = float(np.sum(p * (lp - lq)))
    return a / s - math.log(s), lse_p, lse_q


def margin(logits):
    """The two likeliest ids (the lower id first on a tie) and their gap."""
    order = np.argsort(-logits, kind="stable")
    top, second = int(order[0]), int(order[1])
    return top, second, float(logits[top]) - float(logits[second])


def quantile(sorted_values, q):
    if not sorted_values:
        return 0.0
    x = q * (len(sorted_values) - 1)
    i = int(x)
    if i + 1 >= len(sorted_values):
        return float(sorted_values[-1])
    return float(sorted_values[i] + (x - i) * (sorted_values[i + 1] - sorted_values[i]))


def summarise(kls, top1, nll_p, nll_q):
    kls = sorted(kls)
    n = len(kls)
    return {
        "positions": n,
        "kld": {"mean": (float(np.mean(kls)) if n else 0.0), "median": quantile(kls, 0.5),
                "p90": quantile(kls, 0.9), "p99": quantile(kls, 0.99),
                "p99_9": quantile(kls, 0.999), "p99_99": quantile(kls, 0.9999),
                "max": (float(kls[-1]) if n else 0.0)},
        "top1_agreement": (float(top1) / n) if n else 0.0,
        "ppl": {"reference": (math.exp(sum(nll_p) / n) if n else 0.0),
                "candidate": (math.exp(sum(nll_q) / n) if n else 0.0)},
        "percentile": "linear interpolation between order statistics",
    }


def compare_full(ref_path, cand_path, allow_width_diff=False):
    ref_rows, cand_rows = list(read_nlg(ref_path)), list(read_nlg(cand_path))
    if len(ref_rows) != len(cand_rows):
        raise SystemExit(f"{len(ref_rows)} and {len(cand_rows)} rows: different lengths")
    kls, top1, nll_p, nll_q, per_row = [], 0, [], [], []
    identical = 0
    first_diff = None
    for i, ((rm, rl), (cm, cl)) in enumerate(zip(ref_rows, cand_rows)):
        if rm["history"] != cm["history"] or rm["position"] != cm["position"] or \
                rm["request"] != cm["request"]:
            raise SystemExit(f"row {i}: the captures do not share a history (reference position "
                             f"{rm['position']} hash {rm['history']:#x}, candidate position "
                             f"{cm['position']} hash {cm['history']:#x})")
        if rm["width"] != cm["width"] or rm["column"] != cm["column"]:
            if not allow_width_diff:
                raise SystemExit(f"row {i}: width {rm['width']}/{cm['width']} column "
                                 f"{rm['column']}/{cm['column']}: match the width before comparing "
                                 "(or pass --allow-width-diff for decode vs verify columns at the "
                                 "same position/history/fed token)")
            if rm["fed"] != cm["fed"] or rm["next"] != cm["next"]:
                raise SystemExit(f"row {i}: cross-width rows do not share fed/next tokens "
                                 f"({rm['fed']}/{cm['fed']}, {rm['next']}/{cm['next']})")
        bits_equal = bool(np.array_equal(rl.view(np.uint32), cl.view(np.uint32)))
        kl, lse_p, lse_q = kl_full(rl, cl)
        rt, _, rgap = margin(rl)
        ct, _, cgap = margin(cl)
        top1 += int(rt == ct)
        identical += int(bits_equal)
        if rm["next"] >= 0:
            nll_p.append(lse_p - float(rl[rm["next"]]))
            nll_q.append(lse_q - float(cl[rm["next"]]))
        kls.append(kl)
        dmax = float(np.max(np.abs(rl.astype(np.float64) - cl.astype(np.float64))))
        row = {"position": rm["position"], "width": rm["width"], "column": rm["column"],
               "bit_identical": bits_equal, "kld": kl, "reference_argmax": rt,
               "candidate_argmax": ct, "reference_margin": rgap, "candidate_margin": cgap,
               "max_abs_dlogit": dmax}
        per_row.append(row)
        if not bits_equal and first_diff is None:
            first_diff = dict(row)
    return {"kind": "full vocabulary", "rows": per_row,
            "summary": summarise(kls, top1, nll_p, nll_q),
            "bit_identical_rows": identical, "rows_compared": len(per_row),
            "exact": identical == len(per_row), "first_difference": first_diff,
            "note": "bit equality is the exactness criterion; the KL is a diagnostic"}


def _sparse_margin(values):
    ordered = sorted(values.values(), reverse=True)
    return (ordered[0] - ordered[1]) if len(ordered) > 1 else float("nan")


def compare_sparse(ref_path, cand_path, top):
    def load(path):
        try:
            with open(path, encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        except OSError as err:
            raise SystemExit(f"{path}: cannot open sparse capture ({err})")
    ref, cand = load(ref_path), load(cand_path)
    if len(ref) != len(cand):
        raise SystemExit(f"{len(ref)} and {len(cand)} positions: different lengths")
    kls, top1, per_row, first_diff = [], 0, [], None
    for r, c in zip(ref, cand):
        if r.get("history") != c.get("history") or r.get("position") != c.get("position"):
            raise SystemExit(f"position {r.get('position')}: the captures do not share a history")
        head = {int(t["id"]): float(t["logprob"]) for t in r["top"][:top]}
        cand_map = {int(t["id"]): float(t["logprob"]) for t in c["top"][:top]}
        if not head:
            raise SystemExit("a reference row has no top tokens")
        p_head = sum(math.exp(v) for v in head.values())
        if p_head > 1.0 + 1e-6:
            raise SystemExit(f"position {r['position']}: the reference row's top log-probabilities "
                             f"hold mass {p_head:.6f}: they are not a distribution")
        p_tail = max(0.0, 1.0 - p_head)
        q_head = sum(math.exp(v) for v in cand_map.values())
        q_tail = max(0.0, 1.0 - q_head)
        s = a = 0.0
        for tid, lp in head.items():
            p = math.exp(lp)
            lq = cand_map.get(tid)
            if lq is None:
                lq = math.log(max(q_tail, sys.float_info.min))
            s += p
            a += p * (lp - lq)
        if p_tail > 0:
            s += p_tail
            a += p_tail * (math.log(p_tail) - math.log(max(q_tail, sys.float_info.min)))
        kl = a / s - math.log(s)
        rt = max(head, key=lambda k: (head[k], -k))
        ct = max(cand_map, key=lambda k: (cand_map[k], -k)) if cand_map else None
        top1 += int(rt == ct)
        kls.append(kl)
        row = {"position": r["position"], "kld_coarsened": kl, "reference_argmax": rt,
               "candidate_argmax": ct, "reference_head": len(head), "candidate_head": len(cand_map),
               "shared_head": len(set(head) & set(cand_map)),
               "reference_tail_mass": p_tail, "candidate_tail_mass": q_tail}
        per_row.append(row)
        if rt != ct and first_diff is None:
            first_diff = {"position": r["position"], "reference_argmax": rt,
                          "candidate_argmax": ct, "reference_margin": _sparse_margin(head),
                          "candidate_margin": _sparse_margin(cand_map)}
    return {"kind": "coarsened: the reference's top-K head and one tail bucket, not the full "
                    "vocabulary",
            "top": top, "rows": per_row, "summary": summarise(kls, top1, [], []),
            "exact": None, "first_difference": first_diff,
            "note": "a coarsened KL is a diagnostic; it cannot show that two rows are equal"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["full", "sparse"])
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--allow-width-diff", action="store_true",
                    help="full mode: compare rows of different forward widths (e.g. decode "
                         "width 1 vs verify width w) at the same position, history and fed token")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = compare_full(a.reference, a.candidate, a.allow_width_diff) if a.mode == "full" else \
        compare_sparse(a.reference, a.candidate, a.top)
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    print(text)
    if a.mode == "full":
        return 0 if out["exact"] else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
