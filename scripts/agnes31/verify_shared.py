"""Byte identity of Agnes 3.1 Flash's layers 20-27 with layers 16-19, by streamed SHA-256.

    python scripts/agnes31/verify_shared.py OUT.json

The conversion aliases layers 20-27 to layers 16-19, so their bytes are never read again. This
checks the alias is exact before it is trusted: every tensor of layers 20-27 is streamed from the
hub, hashed, and compared with the hash of the tensor of the same name in layers 16-19. Nothing is
written to disk.

Layer 20-23 are the second visit and 24-27 the third visit of layers 16-19, whose output
projections carry the one-third residual damping in the weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.convert.sources.hf_remote import RemoteSafetensorsSource  # noqa: E402

REPO = "Agnes-AI/Agnes-3.1-Flash"
REVISION = "1dee682a8f3fd044fe6fc58c4306cb39124db1e5"
ROOT = "/home/matt/ninfer-lab/models/agnes31/src"
PAIRS = {20: 16, 21: 17, 22: 18, 23: 19, 24: 16, 25: 17, 26: 18, 27: 19}


def digest(store: RemoteSafetensorsSource, name: str) -> tuple[str, tuple, str, int]:
    info = store.describe(name)
    file = store.weight_map[name]
    hasher = hashlib.sha256()
    step = 64 << 20
    for begin in range(info.offset, info.offset + info.bytes, step):
        end = min(begin + step, info.offset + info.bytes)
        hasher.update(store._read(file, begin, end))
    return hasher.hexdigest(), tuple(info.shape), info.dtype, info.bytes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    store = RemoteSafetensorsSource(REPO, REVISION, ROOT, cache_bytes=1 << 20)
    names = [name for name in store.weight_map
             if name.startswith("model.language_model.layers.")]
    by_layer: dict[int, list[str]] = {}
    for name in names:
        layer = int(name.split("layers.")[1].split(".")[0])
        by_layer.setdefault(layer, []).append(name)

    report = {"pairs": {}, "mismatches": [], "tensors": 0, "bytes": 0}
    for source, target in sorted(PAIRS.items()):
        source_names = sorted(by_layer[source])
        target_names = sorted(by_layer[target])
        if [n.replace(f"layers.{source}.", "layers.N.") for n in source_names] != \
                [n.replace(f"layers.{target}.", "layers.N.") for n in target_names]:
            report["mismatches"].append({"layer": source, "reason": "tensor names differ"})
            continue
        equal = 0
        for source_name, target_name in zip(source_names, target_names):
            a = digest(store, source_name)
            b = digest(store, target_name)
            report["tensors"] += 1
            report["bytes"] += a[3] + b[3]
            if a == b:
                equal += 1
            else:
                report["mismatches"].append({
                    "source": source_name, "target": target_name,
                    "source_digest": a, "target_digest": b,
                })
            print(f"layer {source} == {target}: {source_name.rsplit('.', 2)[-2:]} "
                  f"{'same' if a == b else 'DIFFERENT'}", flush=True)
        report["pairs"][f"{source}->{target}"] = {"tensors": len(source_names), "equal": equal}
        print(f"layer {source} vs {target}: {equal}/{len(source_names)} identical", flush=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}: {report['tensors']} tensors, "
          f"{len(report['mismatches'])} mismatches", flush=True)


if __name__ == "__main__":
    main()
