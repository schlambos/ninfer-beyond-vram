"""Compare float32 logit vectors (engine vs reference) and print agreement metrics."""
from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("reference")
    ap.add_argument("--json-out")
    args = ap.parse_args()
    a = np.fromfile(args.engine, dtype=np.float32)
    b = np.fromfile(args.reference, dtype=np.float32)
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    def ranks(x, n):
        idx = np.argsort(-x, kind="stable")[:n]
        return idx.tolist(), x[idx].tolist()
    top_a, vals_a = ranks(a, 20)
    top_b, vals_b = ranks(b, 20)
    def softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()
    pa, pb = softmax(a), softmax(b)
    out = {
        "vocab": int(a.shape[0]),
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "rms_diff": float(np.sqrt((d * d).mean())),
        "argmax_engine": int(a.argmax()),
        "argmax_reference": int(b.argmax()),
        "argmax_agree": bool(a.argmax() == b.argmax()),
        "engine_top20": top_a,
        "reference_top20": top_b,
        "top20_overlap": len(set(top_a) & set(top_b)),
        "top20_same_order": top_a == top_b,
        "max_prob_diff": float(np.abs(pa - pb).max()),
        "engine_top10_logits": vals_a[:10],
        "reference_top10_logits": vals_b[:10],
    }
    print(json.dumps(out, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
