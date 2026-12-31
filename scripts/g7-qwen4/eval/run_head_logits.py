#!/usr/bin/env python3
"""Run the existing Qwen4 real-model logits reporter over a frozen fixture manifest.

Adapted from scripts/pods/final_logits.sh. One process is launched per fixture so
its model artifact, exact tokens, settings and log stay together.
"""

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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--test-binary", type=Path,
                        default=LAB / "build/qwen4-g7-opt-sm75/tests/ninfer_tests")
    parser.add_argument("--proxy-k", type=int, choices=(0, 128, 256), default=0)
    parser.add_argument("--decode-full", action="store_true",
                        help="use executor.decode with proxy_k=0 instead of executor.forward")
    parser.add_argument("--skip-hash", action="store_true", default=os.environ.get("SKIP_HASH") == "1",
                        help="mark large artifact/test-binary hashes as skipped; hash them independently once")
    args = parser.parse_args()
    if args.decode_full and args.proxy_k != 0:
        parser.error("--decode-full requires --proxy-k 0")
    manifest = json.loads(args.manifest.read_text())
    args.outdir.mkdir(parents=True, exist_ok=False)
    (args.outdir / "logs").mkdir()
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
        bindings = artifact.directory.bindings
        head = artifact.object(bindings["text/output_head"]["object"])
        embedding = artifact.object(bindings["text/token_embedding"]["object"])
    mode = "decode-full" if args.decode_full else "full" if args.proxy_k == 0 else f"proxy{args.proxy_k}"
    run_record = {
        "artifact": str(args.artifact), "artifact_id": artifact_id,
        "artifact_sha256": None if args.skip_hash else sha256(args.artifact),
        "large_hashes_skipped": args.skip_hash,
        "source": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "reporter_sha256": sha256(ROOT / "tests/models/qwen4_exp/test_generate_real.cpp"),
            "runner_sha256": sha256(Path(__file__)),
        },
        "test_binary": str(args.test_binary),
        "test_binary_sha256": None if args.skip_hash else sha256(args.test_binary),
        "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest),
        "mode": mode, "head": {"format": head.format, "layout": head.layout, "shape": head.shape},
        "embedding": {"format": embedding.format, "layout": embedding.layout, "shape": embedding.shape},
        "settings": {
            "devices": "0", "experts": "host", "expert_cache_mib": 2048,
            "kv": "int8", "prefill_chunk": 1024, "ngram_residency": "disk",
            "ngram_io": "buffered", "drafts": 0, "dflash2_drafts": 0,
            "device_profiles": str(PROFILE), "q6k_proxy": "0" if args.proxy_k == 0 else "1",
            "decode_path": "decode" if args.decode_full or args.proxy_k else "forward",
            "fixture_defaults": {k: manifest.get(k) for k in ("token_limit", "prefix", "steps")},
            "fixed_mode_repeats": 2,
        },
        "fixtures": [],
    }
    for fixture in manifest["fixtures"]:
        name = fixture["name"]
        token_limit = fixture.get("token_limit", manifest.get("token_limit"))
        prefix = fixture.get("prefix", manifest.get("prefix"))
        steps = fixture.get("steps", manifest.get("steps"))
        stem = f"{manifest['split']}-{name}-{mode}"
        report = args.outdir / f"{stem}.json"
        log = args.outdir / "logs" / f"{stem}.log"
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("NINFER_QWEN4_EXP_") and k not in
               ("NINFER_TEST_KV", "NINFER_Q6K_PROXY", "NINFER_DEVICE_PROFILES")}
        env.update({
            "NINFER_QWEN4_EXP_ARTIFACT": str(args.artifact),
            "NINFER_QWEN4_EXP_NGRAM_TABLE": str(TABLE),
            "NINFER_QWEN4_EXP_DRAFTS": "0",
            "NINFER_QWEN4_EXP_DFLASH2_DRAFTS": "0",
            "NINFER_QWEN4_EXP_DEVICES": "0",
            "NINFER_QWEN4_EXP_EXPERTS": "host",
            "NINFER_QWEN4_EXP_EXPERT_CACHE_MIB": "2048",
            "NINFER_QWEN4_EXP_PREFILL_CHUNK": "1024",
            "NINFER_QWEN4_EXP_NGRAM_RESIDENCY": "disk",
            "NINFER_QWEN4_EXP_NGRAM_IO": "buffered",
            "NINFER_TEST_KV": "int8",
            "NINFER_DEVICE_PROFILES": str(PROFILE),
            "NINFER_Q6K_PROXY": "0" if args.proxy_k == 0 else "1",
            "NINFER_QWEN4_EXP_LOGITS_REPORT": str(report),
            "NINFER_QWEN4_EXP_LOGITS_PREFIX": str(prefix),
            "NINFER_QWEN4_EXP_LOGITS_STEPS": str(steps),
            "NINFER_QWEN4_EXP_LOGITS_NAME": f"{manifest['split']}-{name}",
            "NINFER_QWEN4_EXP_LOGITS_PROXY_RESCORE_K": str(args.proxy_k),
        })
        if args.decode_full:
            env["NINFER_QWEN4_EXP_LOGITS_DECODE"] = "1"
        if "tokens" in fixture:
            env["NINFER_QWEN4_EXP_LOGITS_TOKENS"] = ",".join(str(int(t)) for t in fixture["tokens"])
            expected_tokens = len(fixture["tokens"])
        else:
            env["NINFER_QWEN4_EXP_LOGITS_TEXT_FILE"] = str(ROOT / fixture["source"])
            env["NINFER_QWEN4_EXP_LOGITS_TOKEN_LIMIT"] = str(token_limit)
            expected_tokens = token_limit
        with log.open("w") as output:
            result = subprocess.run([str(args.test_binary), "ninfer_qwen4_exp_generate_real"],
                                    cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"{stem}: reporter exited {result.returncode}; see {log}")
        data = json.loads(report.read_text())
        if len(data["records"]) != steps or len(data["prefixes"][0]["tokens"]) != expected_tokens:
            raise RuntimeError(f"{stem}: incomplete report geometry")
        expected_path = ("decode-full" if args.decode_full else
                         "forward-full" if args.proxy_k == 0 else "decode-proxy-requested")
        if (data["proxy_rescore_k"] != args.proxy_k or data["kv"] != "int8"
                or data["scoring_path"] != expected_path):
            raise RuntimeError(f"{stem}: report settings differ from the request")
        run_record["fixtures"].append({
            "name": name, "source": fixture.get("source"), "source_sha256": fixture.get("source_sha256"),
            "prefix": prefix, "steps": steps, "token_limit": token_limit,
            "input": "token-ids" if "tokens" in fixture else "text-file",
            "report": str(report), "report_sha256": sha256(report),
            "payload": str(report.with_suffix(report.suffix + ".bf16")),
            "payload_sha256": sha256(report.with_suffix(report.suffix + ".bf16")),
            "log": str(log), "log_sha256": sha256(log),
        })
        print(stem, "records", len(data["records"]), flush=True)
    (args.outdir / "run-manifest.json").write_text(json.dumps(run_record, indent=2) + "\n")


if __name__ == "__main__":
    main()
