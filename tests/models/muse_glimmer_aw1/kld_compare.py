#!/usr/bin/env python3
"""Compare two NINFER_KLD_DUMP raw-logits files over the full vocabulary.

The files contain exact source logits (BF16 widened to float32, or FP32). This script computes
stable log-softmax and KL(reference || candidate) in float64, and reports source-logit differences
separately from metric rounding. Usage: kld_compare.py REFERENCE CANDIDATE OUT.json [--categories JSON]
"""
import json
import math
import struct
import sys


def read_rows(path, limit=None):
    rows = []
    with open(path, "rb") as f:
        magic = f.read(11)
        if magic != b"NINFERKLD1\n":
            raise ValueError(f"{path}: bad magic {magic!r}")
        while True:
            head = f.read(20)
            if not head:
                break
            if len(head) != 20:
                raise ValueError(f"{path}: truncated record header")
            ordinal, target, vocab, dtype = struct.unpack("<QiII", head)
            raw = f.read(vocab * 4)
            if len(raw) != vocab * 4:
                raise ValueError(f"{path}: truncated logits at row {ordinal}")
            values = struct.unpack("<" + "f" * vocab, raw)
            rows.append((ordinal, target, vocab, dtype, values))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def logsoftmax(values):
    # float64 accumulation is deliberate: source-logit equality is reported independently below.
    m = max(values)
    total = 0.0
    for v in values:
        total += math.exp(float(v) - float(m))
    log_total = math.log(total)
    return [float(v) - float(m) - log_total for v in values], m, total


def percentile(sorted_values, q):
    if not sorted_values:
        return None
    at = (len(sorted_values) - 1) * q
    lo = int(math.floor(at))
    hi = int(math.ceil(at))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] * (hi - at) + sorted_values[hi] * (at - lo)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    ref_path, cand_path, out_path = sys.argv[1:4]
    categories = {}
    if "--categories" in sys.argv:
        at = sys.argv.index("--categories")
        categories = json.load(open(sys.argv[at + 1]))
    ref = read_rows(ref_path)
    cand = read_rows(cand_path)
    if len(ref) != len(cand):
        raise ValueError(f"row count differs: {len(ref)} vs {len(cand)}")
    records = []
    exact_logits = 0
    max_logit_delta = 0.0
    top1 = 0
    for (ro, rt, rv, rd, a), (co, ct, cv, cd, b) in zip(ref, cand):
        if (ro, rt, rv) != (co, ct, cv):
            raise ValueError(f"history mismatch at row {ro}: {(ro,rt,rv)} vs {(co,ct,cv)}")
        if rd != cd:
            raise ValueError(f"source dtype mismatch at row {ro}")
        delta = max(abs(float(x) - float(y)) for x, y in zip(a, b))
        max_logit_delta = max(max_logit_delta, delta)
        if all(struct.pack("<f", x) == struct.pack("<f", y) for x, y in zip(a, b)):
            exact_logits += 1
        la, _, _ = logsoftmax(a)
        lb, _, _ = logsoftmax(b)
        kl = 0.0
        for x, y in zip(la, lb):
            p = math.exp(x)
            if p != 0.0:
                kl += p * (x - y)
        top = max(range(rv), key=lambda i: a[i]) == max(range(cv), key=lambda i: b[i])
        top1 += int(top)
        category = "unlabelled"
        for name, ranges in categories.items():
            if any(lo <= ro <= hi for lo, hi in ranges):
                category = name
                break
        records.append({"ordinal": ro, "target": rt, "category": category, "kl": kl,
                        "top1": top, "max_logit_delta": delta})
    values = sorted(r["kl"] for r in records)
    summary = {
        "rows": len(records),
        "exact_source_logit_rows": exact_logits,
        "max_source_logit_delta": max_logit_delta,
        "top1_agreement": top1 / len(records) if records else None,
        "kl_mean": sum(values) / len(values) if values else None,
        "kl_median": percentile(values, .5),
        "kl_p90": percentile(values, .90),
        "kl_p95": percentile(values, .95),
        "kl_p99": percentile(values, .99),
        "kl_max": max(values) if values else None,
        "metric": "KL(reference || candidate), stable float64 full-vocabulary log-softmax",
        "source": "raw BF16-widened or FP32 logits; metric rounding reported separately",
    }
    by_category = {}
    for category in sorted(set(r["category"] for r in records)):
        subset = [r for r in records if r["category"] == category]
        vals = sorted(r["kl"] for r in subset)
        by_category[category] = {
            "rows": len(subset), "kl_mean": sum(vals) / len(vals),
            "kl_max": max(vals), "top1_agreement": sum(r["top1"] for r in subset) / len(subset),
        }
    summary["categories"] = by_category
    summary["worst"] = sorted(records, key=lambda r: r["kl"], reverse=True)[:20]
    json.dump({"summary": summary, "positions": records}, open(out_path, "w"), indent=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
