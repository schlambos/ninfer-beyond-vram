#!/usr/bin/env python3
"""Greedy and fixed-draw sampled agreement over identical teacher-forced BF16 logits.

Reproduces the engine's SplitMix64 uniform, descending candidate order, top-k/top-p/
min-p support and inverse-CDF draw from src/ops/kernel/sampling_device.cuh. Step zero
uses prefill purpose 0 and later steps use decode purpose 1. Speculative accept,
correction and bonus purposes require a round trace and are not inferred here.
Deployed-fixture matches are diagnostics, not proof of a speculative decode path.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pods.compare_logits import read
from compare_head_logits import full_rows, full_summary, proxy_rows, proxy_summary

MASK64 = (1 << 64) - 1
PREFILL_PURPOSE = 0
DECODE_PURPOSE = 1
CANDIDATE_CAP = 64


def splitmix64(value):
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


def sampling_uniform(seed, position, purpose=DECODE_PURPOSE, sub=0):
    key = seed & MASK64
    position_product = ((position & 0xFFFFFFFF) * 0xD1B54A32D192ED03) & MASK64
    key = splitmix64(key ^ position_product)
    purpose_bits = (purpose & 0xFFFFFFFF) << 21
    sub_product = ((sub & 0xFFFFFFFF) * 0x2545F4914F6CDD1D) & MASK64
    key = splitmix64(key ^ purpose_bits ^ sub_product)
    bits = (key >> 40) & 0xFFFFFF
    return np.float32(bits) * np.float32(1.0 / 16777216.0)


def draw(logits, uniform, temperature, top_k, top_p, min_p=0.0):
    """Return (token id, support size, selected normalized probability)."""
    values = np.asarray(logits, dtype=np.float32)
    if temperature == 0.0:
        return int(np.argmax(values)), 1, 1.0
    cap = min(CANDIDATE_CAP, len(values))
    if top_k > 0:
        cap = min(cap, top_k)
    if cap < 1:
        raise ValueError("empty sampling support")
    # Stable sorting preserves the engine's lower-token-id tie break.
    order = np.argsort(-values, kind="stable")[:cap]
    candidates = values[order]
    inverse_temperature = np.float32(1.0) / np.float32(temperature)
    maximum = np.float32(candidates[0] * inverse_temperature)
    probabilities = np.empty(cap, dtype=np.float32)
    total = np.float32(0.0)
    for j in range(cap):
        value = np.exp(np.float32(candidates[j] * inverse_temperature - maximum))
        probabilities[j] = value
        total = np.float32(total + value)
    minimum_threshold = (np.float32(min_p) * probabilities[0]
                         if min_p > 0.0 else np.float32(-1.0))
    top_p_active = np.float32(top_p) < np.float32(1.0)
    top_p_target = np.float32(top_p) * total
    cumulative = np.float32(0.0)
    support = 0
    for j in range(cap):
        if probabilities[j] == 0.0 or (minimum_threshold >= 0.0
                                       and probabilities[j] < minimum_threshold):
            break
        cumulative = np.float32(cumulative + probabilities[j])
        support = j + 1
        if top_p_active and cumulative >= top_p_target:
            break
    support = max(support, 1)
    support_total = np.float32(0.0)
    for j in range(support):
        support_total = np.float32(support_total + probabilities[j])
    inverse_total = np.float32(1.0) / support_total
    for j in range(support):
        probabilities[j] = np.float32(probabilities[j] * inverse_total)
    cumulative = np.float32(0.0)
    for j in range(support):
        cumulative = np.float32(cumulative + probabilities[j])
        if uniform < cumulative:
            return int(order[j]), support, float(probabilities[j])
    return int(order[support - 1]), support, float(probabilities[support - 1])


def deployed_tokens(path, prefixes):
    if path is None:
        return None
    if len(prefixes) != 1:
        raise ValueError("deployed validation expects one report prefix")
    manifest = json.loads(path.read_text())
    tokens = prefixes[0]["tokens"]
    name = prefixes[0].get("name")
    matches = [item for item in manifest["fixtures"]
               if item["tokens"] == tokens and (name or "").endswith(f"-{item['name']}")]
    if len(matches) != 1:
        raise ValueError(f"deployed fixture match count is {len(matches)}, expected one")
    return matches[0]["generated_tokens"]


def compare(baseline_path, candidate_path, args):
    baseline, a = read(baseline_path)
    candidate, b = read(candidate_path)
    for field in ("dtype", "vocab", "domain", "prefill_chunk", "kv", "prefixes", "records"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"teacher-forced reports differ in {field}")
    if args.proxy:
        if baseline.get("proxy_rescore_k", 0) != 0 or candidate.get("proxy_rescore_k", 0) == 0:
            raise ValueError("--proxy needs a full baseline and requested proxy candidate")
    elif baseline.get("proxy_rescore_k", 0) != 0 or candidate.get("proxy_rescore_k", 0) != 0:
        raise ValueError("full mode requires two reports with proxy_rescore_k=0")
    actual = deployed_tokens(args.deployed_fixtures, baseline["prefixes"])
    if actual is not None and len(actual) != len(baseline["records"]):
        raise ValueError("deployed token count differs from report records")
    rows = proxy_rows(baseline, a, candidate, b) if args.proxy else full_rows(baseline, a, candidate, b)
    for record, x, y, row in zip(baseline["records"], a, b, rows, strict=True):
        position = record["prefix"] + record["step"]
        purpose = PREFILL_PURPOSE if record["step"] == 0 else DECODE_PURPOSE
        uniform = sampling_uniform(args.seed, position, purpose)
        reference, reference_support, reference_probability = draw(
            x, uniform, args.temperature, args.top_k, args.top_p, args.min_p)
        candidate_token, candidate_support, candidate_probability = draw(
            y, uniform, args.temperature, args.top_k, args.top_p, args.min_p)
        row.update({
            "position": position, "purpose": purpose, "uniform": float(uniform),
            "reference_sampled": reference, "candidate_sampled": candidate_token,
            "sampled_equal": reference == candidate_token,
            "reference_support": reference_support, "candidate_support": candidate_support,
            "reference_selected_probability": reference_probability,
            "candidate_selected_probability": candidate_probability,
        })
        if actual is not None:
            token = actual[record["step"]]
            row.update({
                "deployed_token": token,
                "reference_matches_deployed": reference == token,
                "candidate_matches_deployed": candidate_token == token,
            })
    summary = proxy_summary(rows) if args.proxy else full_summary(rows)
    summary.update({
        "sampled_agreements": sum(row["sampled_equal"] for row in rows),
        "sampled_agreement": sum(row["sampled_equal"] for row in rows) / len(rows),
        "mean_reference_support": float(np.mean([row["reference_support"] for row in rows])),
        "mean_candidate_support": float(np.mean([row["candidate_support"] for row in rows])),
    })
    if actual is not None:
        for side in ("reference", "candidate"):
            key = f"{side}_matches_deployed"
            summary[key] = sum(row[key] for row in rows)
            summary[f"{side}_deployed_agreement"] = summary[key] / len(rows)
    sampling = {
        "seed": args.seed, "temperature": float(np.float32(args.temperature)),
        "top_k": args.top_k, "top_p": float(np.float32(args.top_p)),
        "min_p": float(np.float32(args.min_p)),
        "purpose": "prefill (0) at step 0; decode (1) thereafter",
        "position": "prefix + step",
        "draw": "full-vocabulary argmax" if args.temperature == 0.0 else "engine SplitMix64 inverse CDF, shared uniform",
        "candidate_cap": CANDIDATE_CAP,
    }
    return {
        "mode": "plain-decode-proxy-sampled" if args.proxy else "full-vocabulary-sampled",
        "baseline": str(baseline_path), "candidate": str(candidate_path),
        "sampling": sampling, "summary": summary, "records": rows,
        "scope": "offline teacher-forced analysis using plain prefill/decode purposes; speculative accept/correction/bonus purposes are not inferred; deployed matches are diagnostic when supplied",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--deployed-fixtures", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.temperature < 0.0 or not 0.0 <= args.top_p <= 1.0 or not 0.0 <= args.min_p <= 1.0:
        parser.error("require temperature >= 0 and top_p/min_p in [0,1]")
    report = compare(args.baseline, args.candidate, args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
