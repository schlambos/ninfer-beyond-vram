"""Convert the 121 GB InfiX-V1-preview checkpoint on a 236 GB Colab disk.

The converter reads every safetensors shard once in parameter order; this driver deletes each shard
as soon as all of its tensors have been read, so the source and the growing .ninfer artifact never
exceed the disk together. The output artifact is identical to a normal `tools.convert --recipe
infix_v1` run (same logical parameters, same order, same formats).
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import sys
from pathlib import Path

import torch


def main(argv=None, *, source_type=None, revision=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("/content/ninfer"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows-per-chunk", type=int, default=16384)
    ap.add_argument("--name", default="infix-v1-preview")
    ap.add_argument("--keep-source", action="store_true")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.repo_root))
    from tools.convert.infix_v1 import build_model, infix_v1, source_tensors
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    base = (source_type or SafetensorsSource)(args.model)
    model = build_model(base)
    config = model.config
    mapping = source_tensors(config)
    order = list(model.parameters)
    pidx = {name: i for i, name in enumerate(order)}
    t2p = {}
    for p, tensors in mapping.items():
        for name in tensors:
            t2p[name] = p
    shard_of = base.weight_map
    by_shard = collections.defaultdict(list)
    for name, file in shard_of.items():
        if name.startswith("dflash/"):
            continue
        p = t2p.get(name)
        if p is None or p not in pidx:
            raise ValueError(f"{name}: source tensor has no conversion owner")
        by_shard[Path(file)].append(pidx[p])
    last_job = {file: max(idxs) for file, idxs in by_shard.items()}
    # Per-file size from the largest tensor map: read file sizes directly.
    file_sizes = {file: Path(file).stat().st_size for file in last_job}
    total = sum(file_sizes.values())
    print(f"source shards: {len(last_job)}, {total / 1e9:.2f} GB; parameters: {len(order)}",
          flush=True)

    class StreamingRecipe(Recipe):
        # cast_direct and MXFP4 import_encoded both probe a row in prepare(). Do that
        # just before writing the tensor so planning only needs headers. Neither
        # method emits auxiliaries for the stored InfiX formats.
        def assign(self, name, *, method, **kwargs):
            @functools.wraps(method)
            def deferred(request):
                def produce(output):
                    prepared = method(request)
                    if prepared.auxiliaries:
                        raise ValueError(f"{name}: unexpected streaming auxiliaries")
                    prepared.produce(output)
                return request.job(produce=produce)
            super().assign(name, method=deferred, **kwargs)

    recipe = StreamingRecipe(model)
    infix_v1(model, recipe, {"base": base})
    deleted = set()

    def progress(index, total_jobs, job):
        # All jobs [0, index) finished writing their artifact objects. Delete every shard whose
        # last reader was among them.
        if not args.keep_source:
            freed = 0
            for file, last in list(last_job.items()):
                if last < index:
                    freed += file_sizes.get(file, 0)
                    try:
                        Path(file).unlink()
                        deleted.add(file)
                    except FileNotFoundError:
                        deleted.add(file)
                    del last_job[file]
            if freed:
                base.close()
            if index % 50 == 0 or index + 1 == total_jobs:
                print(f"[{index}/{total_jobs}] {job.parameters[0]} ({job.spec.format}) "
                      f"deleted {len(deleted)} shards, freed {freed / 1e9:.2f} GB this step",
                      flush=True)

    report = convert(
        model, recipe, args.out, name=args.name,
        provenance={"converter": "ninfer-v4", "recipe": "infix_v1",
                    "sources": {"base": ({"repo": "InfiX-ai/InfiX-V1-preview",
                                          "revision": revision} if revision else
                                         {"path": str(args.model)})},
                    "streaming_deleted_shards": True},
        device="cpu", rows_per_chunk=args.rows_per_chunk, progress=progress)
    if not args.keep_source:
        base.close()
        for file in list(last_job):
            try:
                Path(file).unlink()
                deleted.add(file)
            except FileNotFoundError:
                pass
    print(json.dumps({
        "output": str(args.out), "artifact_id": report["artifact_id"],
        "payload_bytes": report["payload_bytes"], "objects": report["objects"],
        "formats": report["formats"], "seconds": report["seconds"],
        "deleted_shards": len(deleted),
    }, indent=2))


if __name__ == "__main__":
    main()
