#!/usr/bin/env python3
"""Run the existing ninfer-perplexity binary over frozen text slices."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact.reader import Artifact

LAB = Path("/home/matt/ninfer-lab")
ROOT = LAB / "src/qwen4-g7-opt"
TABLE = LAB / "models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
PROFILE = LAB / "config/qwen4/device-profiles.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--cache-mib", default="2048")
    parser.add_argument("--skip-hash", action="store_true", default=os.environ.get("SKIP_HASH") == "1",
                        help="mark large artifact/binary hashes as skipped; hash them independently once")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.outdir.mkdir(parents=True, exist_ok=False)
    (args.outdir / "logs").mkdir()
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
    record = {
        "artifact": str(args.artifact), "artifact_id": artifact_id,
        "artifact_sha256": None if args.skip_hash else sha256(args.artifact), "binary": str(args.binary),
        "binary_sha256": None if args.skip_hash else sha256(args.binary),
        "large_hashes_skipped": args.skip_hash, "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "source": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "runner_sha256": sha256(Path(__file__)),
        },
        "settings": {"context": 4096, "stride": 2048, "kv": "int8", "experts": "host",
                     "embedding": "host", "expert_cache_mib": args.cache_mib,
                     "ngram_residency": "disk", "q6k_proxy": "0", "device_profiles": str(PROFILE)},
        "fixtures": [],
    }
    for fixture in manifest["records"]:
        stem = f"{fixture['split']}-{fixture['name']}"
        output = args.outdir / stem / "ppl"
        output.parent.mkdir()
        log = args.outdir / "logs" / f"{stem}.log"
        command = [
            str(args.binary), str(args.artifact), "--text", fixture["path"],
            "--context", "4096", "--stride", "2048", "--kv-dtype", "int8",
            "--expert-residency", "host", "--embedding-residency", "host",
            "--expert-cache-mib", args.cache_mib, "--ngram-table", str(TABLE),
            "--ngram-residency", "disk", "--output", str(output),
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_")}
        env["NINFER_DEVICE_PROFILES"] = str(PROFILE)
        env["NINFER_Q6K_PROXY"] = "0"
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"{stem}: perplexity exited {result.returncode}; see {log}")
        report_path = output / "report.json"
        report = json.loads(report_path.read_text())
        if report["overall"]["scored_tokens"] <= 0 or report["execution"]["context_tokens"] != 4096 \
                or report["execution"]["stride_tokens"] != 2048 \
                or report["execution"]["kv_dtype"] != "int8-g64":
            raise RuntimeError(f"{stem}: incomplete perplexity report")
        record["fixtures"].append({
            "name": stem, "source": fixture["source"], "source_sha256": fixture["source_sha256"],
            "text": fixture["path"], "text_sha256": fixture["sha256"],
            "report": str(report_path), "report_sha256": sha256(report_path),
            "log": str(log), "log_sha256": sha256(log), "overall": report["overall"],
            "execution": report["execution"], "timing": report["timing"],
        })
        print(stem, report["overall"], flush=True)
    (args.outdir / "run-manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
