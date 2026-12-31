#!/usr/bin/env python3
"""Smoke test: a mini n-gram table artifact through the Pro conversion path (machinery only)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"


def main() -> int:
    root = Path(sys.argv[1])
    rolling = Path(sys.argv[2])
    out = Path(sys.argv[3])
    rows_wanted = int(sys.argv[4]) if len(sys.argv) > 4 else 1_000_000

    from tools.artifact.reader import Artifact
    from tools.convert import agnes_pro
    from tools.convert.methods import cast_direct
    from tools.convert.pipeline import convert
    from tools.convert.qwen4_exp import build_model
    from tools.convert.qwen4_exp_ngram import hf_ngram_source
    from tools.convert.recipe import Recipe
    from tools.convert.sources.logical import LogicalSource
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource

    raw = json.loads((root / "config.json").read_text())
    source = RemoteSafetensorsSource(root, REPO, REVISION, rolling, workers=16,
                                     max_cached_bytes=8 << 30,
                                     config=agnes_pro.normalize_config(raw))
    source.raw_config = raw
    model = build_model(source, components=("ngram",))
    descriptor = model.components["ngram"]["config"]
    width = descriptor["row_width"]
    full = hf_ngram_source(source, descriptor)
    print("descriptor:", {k: descriptor[k] for k in
                          ("rows", "row_width", "ngram_size", "heads_per_ngram", "vocab_size",
                           "eos_token_id")})
    print("heads:", len(descriptor["head_vocab"]), "first head vocab", descriptor["head_vocab"][0],
          "multipliers", descriptor["multipliers"])

    parameter = model.parameters["ngram/table"]
    model.parameters["ngram/table"] = replace(
        parameter, shape=(rows_wanted, width),
        source=LogicalSource((rows_wanted, width), "mini", lambda b, e: full.values(b, e)))
    descriptor["rows"] = rows_wanted
    descriptor["format"] = "bf16"
    descriptor["table_sha256"] = "0" * 64
    recipe = Recipe(model)
    recipe.assign("ngram/table", format="bf16", method=cast_direct,
                  source=model.parameters["ngram/table"].source)
    report = convert(model, recipe, out, name="mini", device="cpu", rows_per_chunk=65536)
    print("wrote", out, report["payload_bytes"], "bytes in", f"{report['seconds']:.1f}s")

    artifact = Artifact(out)
    binding = artifact.directory.bindings["ngram/table"]
    obj_id = binding["parts"][0]["object"] if "parts" in binding else binding["object"]
    obj = artifact.by_id[obj_id]
    print("stored:", obj.format, obj.shape, obj.bytes)
    stored = artifact.read_object(obj.id)  # small enough for a mini table
    values = torch.frombuffer(bytearray(stored), dtype=torch.bfloat16).reshape(rows_wanted, width)
    first = full.values(0, width)
    print("first row matches source:", bool(torch.equal(values[0], first)))
    print("last row matches source:",
          bool(torch.equal(values[-1], full.values((rows_wanted - 1) * width, rows_wanted * width))))
    print("downloaded", source.bytes_downloaded / 2 ** 30, "GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
