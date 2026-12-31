#!/usr/bin/env python3
"""Validate offline greedy/sampled draws against exact deployed generation fixtures.

Each --case is REPORT_DIRECTORY=GENERATION_DIRECTORY, resolved under the evidence
root's logits/ and generation parents respectively. Reports and fixtures are matched
by their complete teacher-forced token sequence and reporter workload-name suffix, not by filename order or split name.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True,
                        metavar="REPORT_DIRECTORY=GENERATION_DIRECTORY")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sampler = Path(__file__).with_name("sampled_logit_agreement.py")
    aggregator = Path(__file__).with_name("aggregate_head_reports.py")
    groups = []
    for case in args.case:
        report_name, separator, generation_name = case.partition("=")
        if not separator or not report_name or not generation_name:
            raise ValueError(f"invalid --case {case!r}")
        report_dir = args.evidence / "logits" / report_name
        generation_dir = args.evidence / generation_name
        fixtures_path = generation_dir / "fixtures.json"
        fixtures = json.loads(fixtures_path.read_text())
        reports = sorted(path for path in report_dir.glob("*.json") if path.name != "run-manifest.json")
        if not reports:
            raise ValueError(f"{report_dir}: no reports")
        paths = []
        greedy_paths = []
        sampled_paths = []
        for report_path in reports:
            report = json.loads(report_path.read_text())
            tokens = report["prefixes"][0]["tokens"]
            workload_name = report["prefixes"][0].get("name", "")
            matches = [item for item in fixtures["fixtures"]
                       if item["tokens"] == tokens and workload_name.endswith(f"-{item['name']}")]
            if len(matches) != 1:
                raise ValueError(f"{report_path}: fixture matches {len(matches)}")
            settings = matches[0].get("settings", {})
            label = f"{report_name}--{generation_name}--{report_path.stem}"
            output = args.out / f"{label}.json"
            command = [
                sys.executable, str(sampler), str(report_path), str(report_path),
                "--seed", str(settings.get("seed", 0)),
                "--temperature", str(settings.get("temperature", 0)),
                "--top-k", str(settings.get("top_k", 20)),
                "--top-p", str(settings.get("top_p", 0.95)),
                "--min-p", str(settings.get("min_p", 0)),
                "--deployed-fixtures", str(fixtures_path), "--out", str(output),
            ]
            with (args.out / f"{label}.out").open("w") as output_log:
                subprocess.run(command, check=True, stdout=output_log)
            paths.append(output)
            if matches[0]["name"].startswith("greedy-"):
                greedy_paths.append(output)
            else:
                sampled_paths.append(output)
        groups.append((f"{report_name}--{generation_name}", paths))
        if greedy_paths:
            groups.append((f"{report_name}--{generation_name}--greedy", greedy_paths))
        if sampled_paths:
            groups.append((f"{report_name}--{generation_name}--sampled", sampled_paths))
    command = [sys.executable, str(aggregator)]
    for label, paths in groups:
        command.extend(["--group", f"{label}=" + ",".join(map(str, paths))])
    command.extend(["--out", str(args.out / "aggregates.json")])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
