#!/usr/bin/env python3
"""Run one saved chat request and preserve its complete response and truncation metadata."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact.reader import Artifact
from run_generation import sha256, post, get, LAB, ROOT, TABLE, PROFILE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--q6k-proxy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--no-speculation", action="store_true")
    parser.add_argument("--skip-hash", action="store_true", default=os.environ.get("SKIP_HASH") == "1")
    args = parser.parse_args()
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
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
    record = {
        "split": args.split, "artifact": str(args.artifact), "artifact_id": artifact_id,
        "artifact_sha256": None if args.skip_hash else sha256(args.artifact),
        "binary": str(args.binary), "binary_sha256": None if args.skip_hash else sha256(args.binary),
        "large_hashes_skipped": args.skip_hash, "command": command,
        "q6k_proxy": args.q6k_proxy, "speculation": "none" if args.no_speculation else "mtp7+lookup8",
        "request": str(args.request), "request_sha256": sha256(args.request),
        "source": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    log_path = args.outdir / "server.log"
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
            body = json.loads(args.request.read_text())
            body["stream"] = False
            body.pop("stream_options", None)
            response = post(base, "/v1/chat/completions", body)
            response_path = args.outdir / "response.json"
            response_path.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
            choice = response["choices"][0]
            message = choice.get("message", {})
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            record.update({
                "response": str(response_path), "response_sha256": sha256(response_path),
                "finish_reason": choice.get("finish_reason"), "usage": response.get("usage"),
                "timings": response.get("timings"),
                "content_chars": len(content), "reasoning_chars": len(reasoning),
                "content_lines": len(content.splitlines()),
                "numbered_lines": sum(bool(re.match(r"^\s*\d+[.)]", line)) for line in content.splitlines()),
                "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "reasoning_sha256": hashlib.sha256(reasoning.encode()).hexdigest(),
                "content_first_lines": content.splitlines()[:3],
                "content_last_lines": content.splitlines()[-3:],
            })
            print(args.split, record["finish_reason"], "content", len(content),
                  "reasoning", len(reasoning), "numbered", record["numbered_lines"], flush=True)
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


if __name__ == "__main__":
    main()
