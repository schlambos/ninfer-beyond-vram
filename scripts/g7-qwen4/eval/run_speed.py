#!/usr/bin/env python3
"""Run the existing G7 workload client against one standalone artifact."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact.reader import Artifact
from run_generation import sha256, get, LAB, ROOT, TABLE, PROFILE

PLAN = "short_prose_1024,short_code_384,med_2k_384,med_9k_384,arch_32k_512,arch_65k_512,arch_131k_1024"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--plan", default=PLAN)
    parser.add_argument("--reqdir", type=Path, default=ROOT / "scripts/g7-qwen4/eval/requests")
    parser.add_argument("--bench-script", type=Path, default=ROOT / "scripts/g7-qwen4/eval/tools/bench.py")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--q6k-proxy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--skip-hash", action="store_true", default=os.environ.get("SKIP_HASH") == "1",
                        help="mark large artifact/binary hashes as skipped; hash them independently once")
    parser.add_argument("--q6k-vec", default=os.environ.get("NINFER_Q6K_VEC"),
                        help="explicit NINFER_Q6K_VEC route for targeted schedule validation")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    command = [
        str(args.binary), str(args.artifact),
        "--ngram-table", str(TABLE), "--ngram-residency", "disk",
        "--model-id", "Qwen4-35B-A3B", "--host", "127.0.0.1", "--port", str(args.port),
        "--max-context", "262144", "--max-concurrency", "1", "--kv-dtype", "int8",
        "--expert-residency", "host", "--embedding-residency", "host",
        "--expert-cache-mib", "auto", "--spec", "mtp", "--draft-tokens", "7",
        "--draft-min-p", "0.8", "--lookup-ngram", "8", "--lookup-draft-tokens", "7",
        "--structured-output", "--device-profile", "auto", "--device-profile-path", str(PROFILE),
    ]
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
        head = artifact.object(artifact.directory.bindings["text/output_head"]["object"])
        embedding = artifact.object(artifact.directory.bindings["text/token_embedding"]["object"])
    record = {
        "split": args.split, "artifact": str(args.artifact), "artifact_id": artifact_id,
        "artifact_sha256": None if args.skip_hash else sha256(args.artifact), "binary": str(args.binary),
        "binary_sha256": None if args.skip_hash else sha256(args.binary),
        "large_hashes_skipped": args.skip_hash,
        "command": command, "q6k_proxy": args.q6k_proxy, "q6k_vec": args.q6k_vec or "automatic",
        "source": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "runner_sha256": sha256(Path(__file__)),
        },
        "head": {"format": head.format, "layout": head.layout, "shape": head.shape},
        "embedding": {"format": embedding.format, "layout": embedding.layout, "shape": embedding.shape},
        "plan": args.plan, "reqdir": str(args.reqdir), "bench_script": str(args.bench_script),
        "bench_script_sha256": sha256(args.bench_script),
    }
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_")}
    env["NINFER_Q6K_PROXY"] = str(args.q6k_proxy)
    if args.q6k_vec is not None:
        env["NINFER_Q6K_VEC"] = args.q6k_vec
    log_path = args.outdir / "server.log"
    bench_log = args.outdir / "bench.out"
    bench_command = [
        sys.executable, str(args.bench_script), "--host", "127.0.0.1", "--port", str(args.port),
        "--reqdir", str(args.reqdir), "--outdir", str(args.outdir / "bench"), "--plan", args.plan,
        "--idle-before", "0", "--idle-after", "0", "--gap", "0", "--server-log", str(log_path),
    ]
    record["bench_command"] = bench_command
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
            with bench_log.open("w") as output:
                result = subprocess.run(bench_command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"workload client exited {result.returncode}; see {bench_log}")
            results = [json.loads(line) for line in (args.outdir / "bench/results.jsonl").read_text().splitlines()]
            expected = sum(len([name for name in round_.split(",") if name]) for round_ in args.plan.split(";"))
            if len(results) != expected or any(row["status"] != 200 for row in results):
                raise RuntimeError(f"incomplete workload results: {len(results)} of {expected}")
            (args.outdir / "stats-end.json").write_text(json.dumps(get(base, "/stats"), indent=2) + "\n")
            record["results"] = [{
                "name": row["name"], "round": row["round"], "rep": row["rep"],
                "prompt_tokens": row["prompt_tokens"], "cached_tokens": row["cached_tokens"],
                "completion_tokens": row["completion_tokens"], "reasoning_tokens": row["reasoning_tokens"],
                "finish_reason": row["finish_reason"], "max_tokens": row["max_tokens"],
                "ttft_s": row["ttft_s"], "ttft_visible_s": row["ttft_visible_s"], "wall_s": row["wall_s"],
                "decode_window_s": row["decode_window_s"], "decode_tok_s": row["decode_tok_s"],
                "stats_delta": row["stats_delta"],
            } for row in results]
            for row in record["results"]:
                print(row["name"], row["completion_tokens"], row["finish_reason"],
                      row["ttft_s"], row["decode_tok_s"], flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    for name, path in (("server_log", log_path), ("bench_log", bench_log),
                       ("results_path", args.outdir / "bench/results.jsonl"),
                       ("events_path", args.outdir / "bench/events.jsonl")):
        record[name] = str(path)
        record[name + "_sha256"] = sha256(path)
    (args.outdir / "run-manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
