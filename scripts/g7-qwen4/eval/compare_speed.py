#!/usr/bin/env python3
"""Compare two run_speed.py manifests without hiding per-workload tradeoffs."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def load(path):
    manifest = json.loads(path.read_text())
    raw = Path(manifest.get("results_path", path.parent / "bench/results.jsonl"))
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    journal = path.parent / "bench/journal.txt"
    entries = []
    pattern = re.compile(
        r"req#(?P<request>\d+) done .*? prompt (?P<prompt>[\d,]+) \| output (?P<output>[\d,]+) \| "
        r"cache (?P<cache>[\d,]+) \([^)]*\) \| "
        r"TTFT (?:(?P<ttft_minutes>\d+)m\s+)?(?P<ttft_value>[\d.]+)\s*(?P<ttft_unit>ms|s) \| "
        r"total (?:(?P<total_minutes>\d+)m\s+)?(?P<total_value>[\d.]+)\s*(?P<total_unit>ms|s) \| "
        r"prefill (?P<prefill>[\d.]+) tok/s \| decode (?P<decode>[\d.]+) tok/s \| "
        r"(?P<acceptance>.*)")
    for line in journal.read_text().splitlines():
        match = pattern.search(line)
        if not match:
            continue
        values = match.groupdict()

        def seconds(prefix):
            minutes = int(values[f"{prefix}_minutes"] or 0)
            value = float(values[f"{prefix}_value"])
            return minutes * 60 + value / (1000 if values[f"{prefix}_unit"] == "ms" else 1)

        entries.append({
            "request": int(values["request"]),
            "prompt_tokens": int(values["prompt"].replace(",", "")),
            "completion_tokens": int(values["output"].replace(",", "")),
            "cached_tokens": int(values["cache"].replace(",", "")),
            "ttft_s": seconds("ttft"), "total_s": seconds("total"),
            "prefill_tok_s": float(values["prefill"]),
            "server_decode_tok_s": float(values["decode"]),
            "acceptance": values["acceptance"],
        })
    return manifest, rows, entries


def percent(new, old):
    return (new / old - 1) * 100 if old not in (None, 0) and new is not None else None


def direction(new, old):
    return "equal" if new == old else "higher" if new > old else "lower"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old_manifest, old_rows, old_journal = load(args.incumbent)
    new_manifest, new_rows, new_journal = load(args.candidate)
    old_by_name = {row["name"]: row for row in old_rows}
    new_by_name = {row["name"]: row for row in new_rows}
    if set(old_by_name) != set(new_by_name):
        raise ValueError("workload names differ")
    old_journal_by_name = {row["name"]: entry for row, entry in zip(old_rows, old_journal, strict=True)}
    new_journal_by_name = {row["name"]: entry for row, entry in zip(new_rows, new_journal, strict=True)}
    rows = []
    for name in old_by_name:
        old, new = old_by_name[name], new_by_name[name]
        old_request_path = Path(old_manifest["reqdir"]) / f"{name}.json"
        new_request_path = Path(new_manifest["reqdir"]) / f"{name}.json"
        old_request = json.loads(old_request_path.read_text())
        new_request = json.loads(new_request_path.read_text())
        old_server = old_journal_by_name[name]
        new_server = new_journal_by_name[name]
        for label, row, server in (("incumbent", old, old_server), ("candidate", new, new_server)):
            if row["prompt_tokens"] != server["prompt_tokens"] or row["completion_tokens"] != server["completion_tokens"]:
                raise ValueError(f"{name}: {label} client/journal token counts differ")
        old_stats, new_stats = old["stats_delta"], new["stats_delta"]
        keys = [
            "counters.committed_decode_tokens", "counters.computed_prefill_tokens", "counters.decode_rounds",
            "speculative.rounds", "speculative.accepted_tokens", "speculative.drafted_tokens",
            "experts.transferred_bytes", "experts.demand_bytes", "experts.round_bytes",
            "experts.miss_service_ns", "experts.miss_requests", "experts.cpu_routes", "experts.hits",
            "ngram_table.read_seconds", "ngram_table.stall_seconds", "ngram_table.stalls",
        ]
        row = {
            "name": name,
            "request_identical": old_request == new_request,
            "request_sha256": {
                "incumbent": hashlib.sha256(old_request_path.read_bytes()).hexdigest(),
                "candidate": hashlib.sha256(new_request_path.read_bytes()).hexdigest(),
            },
            "request": new_request,
            "incumbent": {
                "completion_tokens": old["completion_tokens"], "reasoning_tokens": old["reasoning_tokens"],
                "cached_tokens": old["cached_tokens"], "finish_reason": old["finish_reason"],
                "ttft_s": old["ttft_s"], "ttft_visible_s": old["ttft_visible_s"],
                "wall_s": old["wall_s"], "decode_window_s": old["decode_window_s"],
                "client_decode_tok_s": old["decode_tok_s"], "server": old_server,
            },
            "candidate": {
                "completion_tokens": new["completion_tokens"], "reasoning_tokens": new["reasoning_tokens"],
                "cached_tokens": new["cached_tokens"], "finish_reason": new["finish_reason"],
                "ttft_s": new["ttft_s"], "ttft_visible_s": new["ttft_visible_s"],
                "wall_s": new["wall_s"], "decode_window_s": new["decode_window_s"],
                "client_decode_tok_s": new["decode_tok_s"], "server": new_server,
            },
            "change": {
                "client_decode_percent": percent(new["decode_tok_s"], old["decode_tok_s"]),
                "server_decode_percent": percent(new_server["server_decode_tok_s"], old_server["server_decode_tok_s"]),
                "prefill_percent": percent(new_server["prefill_tok_s"], old_server["prefill_tok_s"]),
                "ttft_percent": percent(new["ttft_s"], old["ttft_s"]),
                "wall_percent": percent(new["wall_s"], old["wall_s"]),
                "client_decode_direction": direction(new["decode_tok_s"], old["decode_tok_s"]),
                "server_decode_direction": direction(new_server["server_decode_tok_s"], old_server["server_decode_tok_s"]),
                "completion_tokens_delta": new["completion_tokens"] - old["completion_tokens"],
                "reasoning_tokens_delta": (new["reasoning_tokens"] or 0) - (old["reasoning_tokens"] or 0),
            },
            "traffic": {key: {"incumbent": old_stats.get(key, 0), "candidate": new_stats.get(key, 0),
                              "delta": new_stats.get(key, 0) - old_stats.get(key, 0)} for key in keys},
        }
        old_accept = old_stats.get("speculative.accepted_tokens", 0)
        new_accept = new_stats.get("speculative.accepted_tokens", 0)
        old_draft = old_stats.get("speculative.drafted_tokens", 0)
        new_draft = new_stats.get("speculative.drafted_tokens", 0)
        row["speculative_acceptance"] = {
            "incumbent": old_accept / old_draft if old_draft else None,
            "candidate": new_accept / new_draft if new_draft else None,
        }
        rows.append(row)
    report = {
        "incumbent_manifest": str(args.incumbent), "candidate_manifest": str(args.candidate),
        "scope": "per-workload measured differences; no mean hides regressions and no acceptance threshold is applied",
        "workloads": rows,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        change = row["change"]
        print(row["name"],
              f"decode {row['incumbent']['client_decode_tok_s']:.3f} -> {row['candidate']['client_decode_tok_s']:.3f}",
              f"({change['client_decode_percent']:+.2f}%)",
              f"server {change['server_decode_percent']:+.2f}%",
              f"prefill {change['prefill_percent']:+.2f}%",
              f"TTFT {change['ttft_percent']:+.2f}%",
              f"tokens {row['incumbent']['completion_tokens']} -> {row['candidate']['completion_tokens']}",
              row["candidate"]["finish_reason"])


if __name__ == "__main__":
    main()
