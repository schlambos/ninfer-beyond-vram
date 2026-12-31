#!/usr/bin/env python3
"""Aggregate compare_head_logits.py reports with record-weighted metrics."""

import argparse
import json
import math
from pathlib import Path


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def aggregate(label, paths):
    reports = [json.loads(path.read_text()) for path in paths]
    modes = {report["mode"] for report in reports}
    if len(modes) != 1:
        raise ValueError(f"{label}: mixed report modes {modes}")
    mode = modes.pop()
    rows = [row for report in reports for row in report["records"]]
    result = {"label": label, "mode": mode, "reports": [str(path) for path in paths],
              "records": len(rows), "per_report": [report["summary"] for report in reports]}
    if mode in ("full-vocabulary", "full-vocabulary-sampled"):
        targeted = [row for row in rows if row["target"] is not None]
        result.update({
            "target_records": len(targeted),
            "top1_agreements": sum(row["top1_equal"] for row in rows),
            "top1_agreement": sum(row["top1_equal"] for row in rows) / len(rows),
            "mean_kl_reference_candidate": mean(rows, "kl_reference_candidate"),
            "max_kl_reference_candidate": max(row["kl_reference_candidate"] for row in rows),
            "mean_relative_l2": mean(rows, "relative_l2"),
            "max_relative_l2": max(row["relative_l2"] for row in rows),
            "max_absolute_logit_error": max(row["max_absolute_logit_error"] for row in rows),
        })
        for side in ("reference", "candidate"):
            key = f"{side}_target_nll"
            total = sum(row[key] for row in targeted)
            result[f"{side}_target_nll_sum"] = total
            result[f"{side}_mean_target_nll"] = total / len(targeted)
            result[f"{side}_pooled_target_perplexity"] = math.exp(total / len(targeted))
    else:
        result.update({
            "proxy_observed_records": sum(row["proxy_floor_observed"] for row in rows),
            "proxy_observed": any(row["proxy_floor_observed"] for row in rows),
            "top1_agreements": sum(row["top1_equal"] for row in rows),
            "top1_agreement": mean(rows, "top1_equal"),
            "top1_shortlist_recalls": sum(row["top1_in_shortlist"] for row in rows),
            "top1_shortlist_recall": mean(rows, "top1_in_shortlist"),
            "mean_top20_recall": mean(rows, "top20_recall"),
            "mean_top20_mass_retained": mean(rows, "top20_mass_retained"),
            "mean_omitted_probability_mass": mean(rows, "omitted_probability_mass"),
            "max_omitted_probability_mass": max(row["omitted_probability_mass"] for row in rows),
            "mean_restricted_l1": mean(rows, "restricted_l1"),
            "mean_top20_l1": mean(rows, "top20_l1"),
            "min_shortlist_rows": min(row["shortlist_rows"] for row in rows),
            "max_shortlist_rows": max(row["shortlist_rows"] for row in rows),
        })
    if rows and all("sampled_equal" in row for row in rows):
        result.update({
            "sampled_agreements": sum(row["sampled_equal"] for row in rows),
            "sampled_agreement": mean(rows, "sampled_equal"),
            "mean_reference_support": mean(rows, "reference_support"),
            "mean_candidate_support": mean(rows, "candidate_support"),
        })
        sampling = {json.dumps(report.get("sampling"), sort_keys=True) for report in reports}
        if len(sampling) == 1:
            result["sampling"] = reports[0].get("sampling")
        for side in ("reference", "candidate"):
            key = f"{side}_matches_deployed"
            if all(key in row for row in rows):
                result[key] = sum(row[key] for row in rows)
                result[f"{side}_deployed_agreement"] = mean(rows, key)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True, metavar="LABEL=REPORT[,REPORT...]")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = []
    for value in args.group:
        label, separator, paths = value.partition("=")
        if not separator or not label or not paths:
            raise ValueError(f"invalid --group {value!r}")
        groups.append(aggregate(label, [Path(path) for path in paths.split(",")]))
    args.out.write_text(json.dumps({"groups": groups}, indent=2, allow_nan=False) + "\n")
    for group in groups:
        print(group["label"], json.dumps({k: v for k, v in group.items() if k not in ("per_report", "reports")}))


if __name__ == "__main__":
    main()
