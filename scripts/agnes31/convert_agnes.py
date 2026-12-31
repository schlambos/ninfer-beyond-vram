"""Convert Agnes 3.1 Flash to a stored-layer NInfer artifact with plain loop visits.

    python scripts/agnes31/convert_agnes.py --out models/agnes31/Agnes-3.1-Flash-STQ.ninfer \
        [--allocation evidence/agnes31/allocation.json] [--stored-layers 0..19,28..47]

The artifact stores the checkpoint's 40 distinct layers; stored layers 16-19 run three
times through the engine's plain loop visits, each visit with states of its own and all
three reading the same expert tables and expert cache pool. The weights come from the
official BF16 release by byte range (tools/convert/sources/hf_remote.py), so the 118 GiB
checkpoint is never on disk; the n-gram table is the existing BF16 artifact, named, not
repacked. `AGNES31_ALLOCATION` (or --allocation) gives STQ widths per expert bank.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "/home/matt/ninfer-lab/donors-agnes/orbitquant/src")

REPO = "Agnes-AI/Agnes-3.1-Flash"
REVISION = "1dee682a8f3fd044fe6fc58c4306cb39124db1e5"
MODEL_DIR = "/home/matt/ninfer-lab/models/agnes31/src"
TABLE = "/home/matt/ninfer-lab/models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"


def plain_loop_config(stored: list[int]) -> dict:
    """The loop component of the stored artifact: release layers 16-19 are the core, run
    three times, with none of the loop adapter's work."""
    core = [stored.index(layer) for layer in (16, 17, 18, 19)]
    if core != list(range(core[0], core[0] + 4)):
        raise ValueError("the stored layers must hold release layers 16-19 contiguously")
    return {
        "architectures": ["LoopedQwen4ExpAdapter"],
        "core_layers": [core[0], core[0] + 4],
        "coda_lora_layers": 0,
        "lora_rank": 0,
        "coda_lora_rank": 0,
        "router_rank": 0,
        "coda_router_rank": 0,
        "lora_alpha": 1.0,
        "mixer_rank": 0,
        "entry_rank": 0,
        "mixer_layers": [],
        "mixer_source": "core_exit",
        "entry_scale": "reference_rms",
        "gate_slots": 2,
        "trained_passes": 3,
        "max_passes": 3,
        "passes": 3,
        "loop_cd": {"omega": 0, "reference": "previous", "rms_match": True, "scope": "stack"},
        "plain": True,
    }


def parse_layers(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if ".." in part:
            begin, end = part.split("..")
            out.extend(range(int(begin), int(end)))
        else:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default="agnes-3.1-flash")
    parser.add_argument("--allocation", default=None)
    parser.add_argument("--stored-layers", default="0..20,28..48")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows-per-chunk", type=int, default=65536)
    parser.add_argument("--cache-mib", type=int, default=8192)
    args = parser.parse_args()

    if args.allocation:
        os.environ["AGNES31_ALLOCATION"] = args.allocation

    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.qwen4_exp import build_model
    from tools.convert.recipe import Recipe
    from tools.convert.sources.hf_remote import RemoteSafetensorsSource

    sys.path.insert(0, "scripts/agnes31")
    from agnes31_stq import agnes31_stq

    stored = parse_layers(args.stored_layers)
    base = RemoteSafetensorsSource(REPO, REVISION, MODEL_DIR, cache_bytes=args.cache_mib << 20)
    table = Artifact(TABLE)
    model = build_model(
        base,
        components=("text", "mtp", "loop"),
        companions={"loop_config": plain_loop_config(stored)},
        stored_layers=tuple(stored),
    )
    recipe = Recipe(model)
    agnes31_stq(model, recipe, {"ngram": table})

    def progress(index, total, job):
        label = job.parameters[0]
        if len(job.parameters) > 1:
            label += f" (+{len(job.parameters) - 1})"
        print(f"[{index + 1}/{total}] {label}: {job.spec.format} {job.spec.shape}", flush=True)

    report = convert(
        model, recipe, args.out, name=args.name,
        provenance={
            "converter": "ninfer-v4",
            "recipe": "scripts/agnes31/convert_agnes.py + agnes31_stq",
            "sources": {"base": {"path": str(base.path)}, "ngram": {"path": TABLE}},
            "stored_layers": stored,
        },
        device=args.device, rows_per_chunk=args.rows_per_chunk, progress=progress,
    )
    print(f"wrote {args.out}: {report['objects']} objects, "
          f"{report['payload_bytes'] / 2**30:.2f} GiB, {report['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
