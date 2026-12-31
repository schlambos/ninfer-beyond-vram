#!/usr/bin/env python3
"""SHA-256 every tensor of the repeated block's stored copies (layers 24..31), streamed from the hub.

The forward pass runs those layers through their identical source layers (20..23), so their bytes
are hashed here instead: the converter aliases a repeated layer only when every tensor of the two
copies hashes the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--rolling", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs=2, default=(24, 32))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-cached-bytes", type=int, default=12 << 30)
    args = parser.parse_args(argv)

    from tools.convert import agnes_pro
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource

    raw = json.loads((args.hf_root / "config.json").read_text())
    source = RemoteSafetensorsSource(args.hf_root, REPO, REVISION, args.rolling,
                                     workers=args.workers,
                                     max_cached_bytes=args.max_cached_bytes,
                                     config=agnes_pro.normalize_config(raw))
    digests = {}
    for layer in range(args.layers[0], args.layers[1]):
        started = time.perf_counter()
        prefix = f"model.language_model.layers.{layer}."
        names = sorted(name for name in source.weight_map if name.startswith(prefix))
        for name in names:
            info = source.describe(name)
            tensor = source.read_flat(name)
            digests[name] = hashlib.sha256(
                tensor.view(torch_uint8()).numpy().tobytes()).hexdigest()
        print(f"layer {layer}: {len(names)} tensors hashed in "
              f"{time.perf_counter() - started:.0f}s, "
              f"{source.bytes_downloaded / 2 ** 30:.1f} GiB downloaded", flush=True)
    args.out.write_text(json.dumps({"digests": digests}))
    print(f"wrote {args.out}: {len(digests)} digests", flush=True)
    return 0


def torch_uint8():
    import torch

    return torch.uint8


if __name__ == "__main__":
    sys.exit(main())
