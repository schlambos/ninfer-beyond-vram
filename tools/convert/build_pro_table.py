#!/usr/bin/env python3
"""Build the Agnes 3.1 Pro n-gram table artifact (BF16 rows, logical row order) on schllm.

Two bounded passes over the hub's 128 shards, as the artifact names the table's SHA-256 before any
payload is written: pass 1 hashes the stored bytes, pass 2 writes them. No table-sized temporary
file and no download cache is left behind; the rolling cache holds one shard at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf-root", type=Path, required=True,
                        help="the release's small files (config, index, tokenizer)")
    parser.add_argument("--rolling", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows-per-chunk", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-cached-bytes", type=int, default=24 << 30)
    parser.add_argument("--digest-only", action="store_true")
    args = parser.parse_args(argv)

    from tools.convert import agnes_pro
    from tools.convert.methods import cast_direct
    from tools.convert.pipeline import convert
    from tools.convert.qwen4_exp import build_model
    from tools.convert.qwen4_exp_ngram import hf_ngram_source
    from tools.convert.recipe import Recipe
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource

    raw = json.loads((args.hf_root / "config.json").read_text())
    normalized = agnes_pro.normalize_config(raw)
    source = RemoteSafetensorsSource(args.hf_root, REPO, REVISION, args.rolling,
                                     workers=args.workers,
                                     max_cached_bytes=args.max_cached_bytes,
                                     config=normalized)
    source.raw_config = raw
    model = build_model(source, components=("ngram",))
    descriptor = model.components["ngram"]["config"]
    rows, width = descriptor["rows"], descriptor["row_width"]
    table = hf_ngram_source(source, descriptor)
    print(f"table: {rows} rows x {width} values, {rows * width * 2 / 2 ** 30:.4f} GiB of BF16",
          flush=True)

    started = time.perf_counter()
    digest = hashlib.sha256()
    chunk = args.rows_per_chunk * width
    for begin in range(0, rows * width, chunk):
        end = min(rows * width, begin + chunk)
        values = table.values(begin, end)
        digest.update(values.view(torch.uint8).numpy().tobytes())
        if (begin // chunk) % 64 == 0:
            done = end / (rows * width)
            print(f"  [digest] {done * 100:5.1f}%  {source.bytes_downloaded / 2 ** 30:.1f} GiB "
                  f"downloaded, {time.perf_counter() - started:.0f}s", flush=True)
    table_sha256 = digest.hexdigest()
    print(f"pass 1 digest: {table_sha256} ({time.perf_counter() - started:.0f}s)", flush=True)
    descriptor["format"] = "bf16"
    descriptor["table_sha256"] = table_sha256
    if args.digest_only:
        print(json.dumps({"table_sha256": table_sha256, "rows": rows, "row_width": width}))
        return 0

    source.close()  # every shard is fetched again for the payload pass
    recipe = Recipe(model)
    recipe.assign("ngram/table", format="bf16", method=cast_direct, source=table)
    report = convert(model, recipe, args.out, name="Agnes-3.1-Pro-ngram-bf16",
                     provenance={"repo": REPO, "revision": REVISION, "source": "HF BF16 shards",
                                 "format": "bf16", "table_sha256": table_sha256,
                                 "passes": "sha256 then payload"},
                     device="cpu", rows_per_chunk=args.rows_per_chunk)
    print(f"wrote {args.out}: {report['payload_bytes']} payload bytes, "
          f"{report['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
