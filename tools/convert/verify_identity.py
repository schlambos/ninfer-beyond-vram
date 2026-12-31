#!/usr/bin/env python3
"""Prove the repeated block identical from pass 1's streamed SHA-256 digests, and write the map the
converter aliases by. Every tensor of a target layer must match its source layer's tensor of the
same name; a single mismatch refuses the alias.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALIASED = {24: 20, 25: 21, 26: 22, 27: 23, 28: 20, 29: 21, 30: 22, 31: 23}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--identity", type=Path, nargs="+", required=True,
                        help="pass-1 digests and the repeated block's own digests")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    digests = {}
    for path in args.identity:
        digests.update(json.loads(path.read_text())["digests"])
    prefix = "model.language_model.layers."
    by_layer: dict[int, dict[str, str]] = {}
    for name, digest in digests.items():
        if not name.startswith(prefix):
            continue
        layer, _, rest = name[len(prefix):].partition(".")
        by_layer.setdefault(int(layer), {})[rest] = digest

    verified = {}
    for target, source in sorted(ALIASED.items()):
        want, have = by_layer.get(source), by_layer.get(target)
        if not want or not have:
            raise SystemExit(f"layer {target}/{source}: pass 1 hashed neither")
        if set(want) != set(have):
            raise SystemExit(f"layer {target} and {source} hold different tensors")
        mismatched = sorted(name for name in want if want[name] != have[name])
        if mismatched:
            raise SystemExit(f"layer {target} differs from {source} in {mismatched[:4]}")
        verified[str(target)] = source
        print(f"layer {target} == layer {source}: {len(want)} tensors identical", flush=True)
    args.out.write_text(json.dumps(verified, indent=1))
    print(f"wrote {args.out} with {len(verified)} verified aliases", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
