#!/usr/bin/env python3
"""A uniform-width plan for a qualification slice (no calibration; not the deployment plan)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NUM_EXPERTS = 512


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs=2, required=True)
    parser.add_argument("--width", type=float, default=2.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = {"layers": {str(layer): {"gate_up_widths": [args.width] * NUM_EXPERTS,
                                    "down_widths": [args.width] * NUM_EXPERTS}
                       for layer in range(args.layers[0], args.layers[1])},
            "summary": {"method": "uniform qualification plan", "width": args.width}}
    args.out.write_text(json.dumps(plan))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
