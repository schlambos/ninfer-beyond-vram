#!/usr/bin/env python3
"""Analyze existing Qwen4 full-logit reports, including proxy shortlist loss.

Adapted from scripts/pods/compare_logits.py. Full mode compares two full-vocabulary
reports. --proxy compares a full report with a requested plain-decode proxy report and
measures omitted candidates/mass instead of calling shortlist rescoring exact.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pods.compare_logits import read

FLOOR = -1.0e30


def logsoft(values):
    peak = float(np.max(values))
    return values - peak - math.log(float(np.exp(values - peak).sum()))


def geometry(baseline, candidate, proxy):
    fields = ["dtype", "vocab", "domain", "prefill_chunk", "kv", "prefixes", "records"]
    for field in fields:
        if baseline[field] != candidate[field]:
            raise ValueError(f"teacher-forced reports differ in {field}")
    if proxy:
        if baseline.get("proxy_rescore_k", 0) != 0 or candidate.get("proxy_rescore_k", 0) == 0:
            raise ValueError("--proxy needs a full baseline and a requested proxy candidate")
    elif baseline.get("proxy_rescore_k", 0) != 0 or candidate.get("proxy_rescore_k", 0) != 0:
        raise ValueError("full mode requires two reports with proxy_rescore_k=0")


def targets(report):
    prefixes = {item["prefix"]: item["tokens"] for item in report["prefixes"]}
    result = []
    for record in report["records"]:
        tokens = prefixes[record["prefix"]]
        index = record["prefix"] + record["step"]
        result.append(int(tokens[index]) if index < len(tokens) else None)
    return result


def full_rows(baseline, a, candidate, b):
    wanted = targets(baseline)
    rows = []
    for record, target, x, y in zip(baseline["records"], wanted, a, b, strict=True):
        px, py = logsoft(x), logsoft(y)
        first, second = int(np.argmax(x)), int(np.argmax(y))
        partition = np.partition(x, -2)[-2:]
        row = {
            "prefix": record["prefix"], "step": record["step"], "target": target,
            "reference_top1": first, "candidate_top1": second,
            "top1_equal": first == second,
            "reference_top1_margin": float(partition[1] - partition[0]),
            "relative_l2": float(np.linalg.norm(y - x) / np.linalg.norm(x)),
            "max_absolute_logit_error": float(np.max(np.abs(y - x))),
            "kl_reference_candidate": float(np.sum(np.exp(px) * (px - py))),
        }
        if target is not None:
            row["reference_target_nll"] = float(-px[target])
            row["candidate_target_nll"] = float(-py[target])
        rows.append(row)
    return rows


def full_summary(rows):
    targeted = [row for row in rows if row["target"] is not None]
    result = {
        "records": len(rows),
        "target_records": len(targeted),
        "top1_agreements": sum(row["top1_equal"] for row in rows),
        "top1_agreement": sum(row["top1_equal"] for row in rows) / len(rows),
        "mean_kl_reference_candidate": float(np.mean([row["kl_reference_candidate"] for row in rows])),
        "max_kl_reference_candidate": max(row["kl_reference_candidate"] for row in rows),
        "mean_relative_l2": float(np.mean([row["relative_l2"] for row in rows])),
        "max_relative_l2": max(row["relative_l2"] for row in rows),
        "max_absolute_logit_error": max(row["max_absolute_logit_error"] for row in rows),
    }
    if targeted:
        for side in ("reference", "candidate"):
            nll = [row[f"{side}_target_nll"] for row in targeted]
            result[f"{side}_mean_target_nll"] = float(np.mean(nll))
            result[f"{side}_pooled_target_perplexity"] = float(math.exp(np.mean(nll)))
    return result


def proxy_rows(baseline, a, candidate, b):
    rows = []
    for record, x, y in zip(baseline["records"], a, b, strict=True):
        domain = baseline["domain"]
        x, y = x[:domain], y[:domain]
        shortlist = y > FLOOR
        px = np.exp(logsoft(x))
        py = np.exp(logsoft(y))
        first, second = int(np.argmax(x)), int(np.argmax(y))
        k = min(20, domain)
        top = np.argpartition(x, -k)[-k:]
        retained = top[shortlist[top]]
        top_mass = float(px[top].sum())
        retained_mass = float(px[retained].sum())
        union = np.union1d(top, np.flatnonzero(shortlist))
        full_restricted = px[union] / px[union].sum()
        proxy_restricted = py[union] / py[union].sum()
        top_full = px[top] / top_mass
        top_proxy = py[top] / py[top].sum() if py[top].sum() > 0 else np.zeros(k)
        rows.append({
            "prefix": record["prefix"], "step": record["step"],
            "proxy_floor_observed": bool((~shortlist).any()),
            "shortlist_rows": int(shortlist.sum()),
            "reference_top1": first, "proxy_top1": second,
            "top1_equal": first == second,
            "top1_in_shortlist": bool(shortlist[first]),
            "top20_recall": float(len(retained) / k),
            "top20_mass_retained": retained_mass / top_mass if top_mass else None,
            "omitted_probability_mass": float(px[~shortlist].sum()),
            "restricted_l1": float(0.5 * np.abs(full_restricted - proxy_restricted).sum()),
            "top20_l1": float(0.5 * np.abs(top_full - top_proxy).sum()),
        })
    return rows


def proxy_summary(rows):
    observed = [row for row in rows if row["proxy_floor_observed"]]
    result = {
        "records": len(rows),
        "proxy_observed_records": len(observed),
        "proxy_observed": bool(observed),
        "top1_agreements": sum(row["top1_equal"] for row in rows),
        "top1_agreement": sum(row["top1_equal"] for row in rows) / len(rows),
        "top1_shortlist_recalls": sum(row["top1_in_shortlist"] for row in rows),
        "top1_shortlist_recall": sum(row["top1_in_shortlist"] for row in rows) / len(rows),
        "mean_top20_recall": float(np.mean([row["top20_recall"] for row in rows])),
        "mean_top20_mass_retained": float(np.mean([row["top20_mass_retained"] for row in rows])),
        "mean_omitted_probability_mass": float(np.mean([row["omitted_probability_mass"] for row in rows])),
        "max_omitted_probability_mass": max(row["omitted_probability_mass"] for row in rows),
        "mean_restricted_l1": float(np.mean([row["restricted_l1"] for row in rows])),
        "mean_top20_l1": float(np.mean([row["top20_l1"] for row in rows])),
        "min_shortlist_rows": min(row["shortlist_rows"] for row in rows),
        "max_shortlist_rows": max(row["shortlist_rows"] for row in rows),
    }
    if not observed:
        result["warning"] = "No proxy floor was observed; the requested proxy path was not demonstrated."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline, a = read(args.baseline)
    candidate, b = read(args.candidate)
    geometry(baseline, candidate, args.proxy)
    rows = proxy_rows(baseline, a, candidate, b) if args.proxy else full_rows(baseline, a, candidate, b)
    summary = proxy_summary(rows) if args.proxy else full_summary(rows)
    report = {
        "mode": "plain-decode-proxy" if args.proxy else "full-vocabulary",
        "baseline": str(args.baseline), "candidate": str(args.candidate),
        "baseline_execution": {k: baseline.get(k) for k in
                               ("residency", "devices", "dma_share", "kv", "prefill_chunk", "proxy_rescore_k", "scoring_path")},
        "candidate_execution": {k: candidate.get(k) for k in
                                ("residency", "devices", "dma_share", "kv", "prefill_chunk", "proxy_rescore_k", "scoring_path")},
        "scope": "identical teacher-forced inputs; bounded reference, not a full-stock-teacher claim",
        "summary": summary, "records": rows,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
