#!/usr/bin/env python3
"""Generate exact token-ID workloads on one standalone G7 Qwen4 artifact.

Uses the existing /tokenize and llama.cpp /completion endpoints. return_tokens
captures deployed IDs without logprobs (which would force the full-head fallback).
The server uses the installed launch settings; cache_prompt=false keeps requests
independent. Adapted from measure.py and the AW2 simdump.py request pattern.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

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


def post(base, path, body, timeout=3600):
    request = urllib.request.Request(base + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: HTTP {error.code}: {error.read().decode()}") from error


def get(base, path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--q6k-proxy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--skip-hash", action="store_true", default=os.environ.get("SKIP_HASH") == "1",
                        help="mark large artifact/binary hashes as skipped; hash them independently once")
    parser.add_argument("--no-speculation", action="store_true",
                        help="use --spec none and omit draft/lookup options for plain-decode validation")
    args = parser.parse_args()
    workloads = json.loads(args.workloads.read_text())
    args.outdir.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    command = [
        str(args.binary), str(args.artifact),
        "--ngram-table", str(TABLE), "--ngram-residency", "disk",
        "--model-id", "Qwen4-35B-A3B", "--host", "127.0.0.1", "--port", str(args.port),
        "--max-context", "262144", "--max-concurrency", "1", "--kv-dtype", "int8",
        "--expert-residency", "host", "--embedding-residency", "host",
        "--expert-cache-mib", "auto",
    ]
    if args.no_speculation:
        command += ["--spec", "none"]
    else:
        command += ["--spec", "mtp", "--draft-tokens", "7", "--draft-min-p", "0.8",
                    "--lookup-ngram", "8", "--lookup-draft-tokens", "7"]
    command += ["--structured-output", "--device-profile", "auto",
                "--device-profile-path", str(PROFILE)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_")}
    env["NINFER_Q6K_PROXY"] = str(args.q6k_proxy)
    log_path = args.outdir / "server.log"
    fixtures = []
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
        head = artifact.object(artifact.directory.bindings["text/output_head"]["object"])
        embedding = artifact.object(artifact.directory.bindings["text/token_embedding"]["object"])
    record = {
        "split": args.split, "artifact": str(args.artifact), "artifact_id": artifact_id,
        "artifact_sha256": None if args.skip_hash else sha256(args.artifact), "binary": str(args.binary),
        "binary_sha256": None if args.skip_hash else sha256(args.binary),
        "large_hashes_skipped": args.skip_hash,
        "command": command, "q6k_proxy": args.q6k_proxy,
        "speculation": "none" if args.no_speculation else "mtp7+lookup8",
        "workloads": str(args.workloads), "workloads_sha256": sha256(args.workloads),
        "source": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "runner_sha256": sha256(Path(__file__)),
        },
        "head": {"format": head.format, "layout": head.layout, "shape": head.shape},
        "embedding": {"format": embedding.format, "layout": embedding.layout, "shape": embedding.shape},
        "fixtures": [],
    }
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=LAB, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready = False
            for _ in range(480):
                if process.poll() is not None:
                    raise RuntimeError(f"server exited {process.returncode}; see {log_path}")
                try:
                    get(base, "/health", timeout=2)
                    ready = True
                    break
                except Exception:
                    time.sleep(0.25)
            if not ready:
                raise RuntimeError(f"server did not become ready; see {log_path}")
            (args.outdir / "models.json").write_text(json.dumps(get(base, "/v1/models"), indent=2) + "\n")
            (args.outdir / "stats-start.json").write_text(json.dumps(get(base, "/stats"), indent=2) + "\n")
            for item in workloads["fixtures"]:
                name = item["name"]
                tokenized = post(base, "/tokenize", {"model": "Qwen4-35B-A3B", "content": item["prompt"]})
                prompt_ids = tokenized["tokens"]
                body = {
                    "model": "Qwen4-35B-A3B", "prompt": prompt_ids,
                    "n_predict": item.get("n_predict", 64), "return_tokens": True,
                    "cache_prompt": False, **item.get("settings", {}),
                }
                response = post(base, "/completion", body)
                generated = response["tokens"]
                if response["tokens_evaluated"] != len(prompt_ids) or response["tokens_predicted"] != len(generated):
                    raise RuntimeError(f"{name}: token counts do not match the response")
                if not generated:
                    raise RuntimeError(f"{name}: empty generation")
                response_path = args.outdir / f"{name}-response.json"
                response_path.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
                tokenized_path = args.outdir / f"{name}-tokenized.json"
                tokenized_path.write_text(json.dumps(tokenized, ensure_ascii=False, indent=2) + "\n")
                fixture = {
                    "name": name, "source": f"generated://{args.split}/{name}",
                    "source_sha256": sha256(response_path),
                    "prompt": item["prompt"], "prompt_tokens": prompt_ids,
                    "settings": item.get("settings", {}), "n_predict": item.get("n_predict", 64),
                    "tokens": prompt_ids + generated, "prefix": len(prompt_ids), "steps": len(generated),
                    "generated_tokens": generated, "content": response["content"],
                    "content_sha256": hashlib.sha256(response["content"].encode()).hexdigest(),
                    "token_ids_sha256": hashlib.sha256(",".join(map(str, generated)).encode()).hexdigest(),
                    "finish_reason": response["stop_type"], "response": str(response_path),
                    "tokenized": str(tokenized_path), "resolved_generation_settings": response["generation_settings"],
                    "timings": response["timings"],
                }
                fixtures.append(fixture)
                record["fixtures"].append(fixture)
                print(name, "prompt", len(prompt_ids), "generated", len(generated),
                      fixture["content_sha256"][:16], fixture["token_ids_sha256"][:16], flush=True)
            (args.outdir / "stats-end.json").write_text(json.dumps(get(base, "/stats"), indent=2) + "\n")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    record["server_log"] = str(log_path)
    record["server_log_sha256"] = sha256(log_path)
    (args.outdir / "run-manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    manifest = {"split": args.split, "fixtures": fixtures}
    (args.outdir / "fixtures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
