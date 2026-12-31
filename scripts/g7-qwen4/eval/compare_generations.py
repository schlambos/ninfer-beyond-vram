#!/usr/bin/env python3
"""Compare exact generated token streams from run_generation.py directories."""

import argparse
import json
from pathlib import Path


def load(path):
    data = json.loads((path / "fixtures.json").read_text())
    return {item["name"]: item for item in data["fixtures"]}


def difference(a, b):
    left, right = a["generated_tokens"], b["generated_tokens"]
    first = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
    if first is None and len(left) != len(right):
        first = min(len(left), len(right))
    return {
        "token_ids_equal": left == right,
        "content_equal": a["content"] == b["content"],
        "left_tokens": len(left), "right_tokens": len(right),
        "matching_prefix_tokens": first if first is not None else min(len(left), len(right)),
        "first_difference": None if first is None else {
            "index": first,
            "left": left[first] if first < len(left) else None,
            "right": right[first] if first < len(right) else None,
        },
        "left_content_sha256": a["content_sha256"], "right_content_sha256": b["content_sha256"],
        "left_token_ids_sha256": a["token_ids_sha256"], "right_token_ids_sha256": b["token_ids_sha256"],
        "left_finish": a["finish_reason"], "right_finish": b["finish_reason"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--candidate-full", type=Path)
    parser.add_argument("--candidate-deployed", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    modes = {name: load(path) for name, path in (
        ("reference", args.reference), ("incumbent", args.incumbent),
        ("candidate-full", args.candidate_full), ("candidate-deployed", args.candidate_deployed))
        if path is not None}
    names = list(modes["reference"])
    for name, fixtures in modes.items():
        if set(fixtures) != set(names):
            raise ValueError(f"{name}: workload names differ")
    rows = []
    for name in names:
        reference = modes["reference"][name]
        row = {"name": name, "prompt_tokens_equal": {}, "resolved_settings_equal": {}, "comparisons": {}}
        for mode, fixtures in modes.items():
            item = fixtures[name]
            row["prompt_tokens_equal"][mode] = item["prompt_tokens"] == reference["prompt_tokens"]
            row["resolved_settings_equal"][mode] = item["resolved_generation_settings"] == reference["resolved_generation_settings"]
            if mode != "reference":
                row["comparisons"][f"reference-vs-{mode}"] = difference(reference, item)
        if "candidate-full" in modes and "candidate-deployed" in modes:
            row["comparisons"]["candidate-full-vs-deployed"] = difference(
                modes["candidate-full"][name], modes["candidate-deployed"][name])
        rows.append(row)
    summary = {}
    for row in rows:
        for pair, result in row["comparisons"].items():
            current = summary.setdefault(pair, {"workloads": 0, "token_ids_equal": 0, "content_equal": 0})
            current["workloads"] += 1
            current["token_ids_equal"] += result["token_ids_equal"]
            current["content_equal"] += result["content_equal"]
    report = {"summary": summary, "workloads": rows,
              "directories": {name: str(path) for name, path in (
                  ("reference", args.reference), ("incumbent", args.incumbent),
                  ("candidate-full", args.candidate_full), ("candidate-deployed", args.candidate_deployed))
                  if path is not None},
              "scope": "exact output differences only; not a standalone intelligence judgment"}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
