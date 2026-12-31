"""Choose STQ widths from the saved calibration costs and the G7 working set.

    python scripts/agnes31/plan_precision.py --stats stats.json \
        --expert-mean-bits 3.5 --trunk-mean-bits 6.0 --out-allocation allocation.json
    python scripts/agnes31/plan_precision.py --stats stats.json --report

Costs and sizes come from scripts/agnes31/calibrate.py's BF16 pass (expert banks:
gate_up [1024, 2048] and down [2048, 512] per routed expert; trunk projections by
artifact name). plan_bits (OrbitQuant calibration/bits.py) spends a mean width over the
STQ error/width curve. The report shows expected output error and the exact STQ payload
bytes of the expert banks (trellis_tiles_m16_v1 geometry: rate/128 byte per weight plus a
BF16 row norm), so precision and the G7 host/GPU working set can be compared side by side.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/matt/ninfer-lab/donors-agnes/orbitquant/src")


def align_up(value: int, alignment: int = 256) -> int:
    return (value + alignment - 1) // alignment * alignment


def stq_bytes(shape: tuple[int, int], bits: float) -> int:
    n, k = shape
    rate = round(bits * 16)
    if abs(rate / 16 - bits) > 1e-9:
        raise ValueError(f"width {bits} is not a multiple of 1/8 bit")
    code = n * (k * rate // 128)
    return align_up(code, 256) + 2 * n


def expert_shapes(names, sizes):
    shapes = {}
    for name in names:
        rows_cols = sizes[name]
        shapes[name] = (1024, 2048) if rows_cols == 1024 * 2048 else (2048, 512)
    return shapes


def stq_expert_layer_bytes(bits_by_role: dict[str, float]) -> float:
    """Bytes of the 256 experts of one layer given gate_up/down widths."""
    per_expert = (stq_bytes((1024, 2048), bits_by_role["gate_up"]) +
                  stq_bytes((2048, 512), bits_by_role["down"]))
    return 256 * per_expert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", required=True)
    parser.add_argument("--out-allocation", default=None)
    parser.add_argument("--expert-mean-bits", type=float, default=3.5)
    parser.add_argument("--trunk-mean-bits", type=float, default=6.0)
    parser.add_argument("--expert-min-bits", type=float, default=2.0)
    parser.add_argument("--expert-max-bits", type=float, default=6.0)
    parser.add_argument("--trunk-min-bits", type=float, default=4.0)
    parser.add_argument("--trunk-max-bits", type=float, default=7.5)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    from orbitquant.calibration.bits import plan_bits
    from orbitquant.codebooks.stq import GAUSSIAN_NMSE

    stats = json.loads(Path(args.stats).read_text())
    expert_cost, expert_size = stats["expert_cost"], stats["expert_size"]
    trunk_cost, trunk_size = stats["trunk_cost"], stats["trunk_size"]
    expert_widths = tuple(w for w in sorted(GAUSSIAN_NMSE)
                          if args.expert_min_bits <= w <= args.expert_max_bits)
    trunk_widths = tuple(w for w in sorted(GAUSSIAN_NMSE)
                         if args.trunk_min_bits <= w <= args.trunk_max_bits)

    def plan(mean_bits):
        e = plan_bits(expert_cost, expert_size, mean_bits=mean_bits,
                      widths=expert_widths, error=GAUSSIAN_NMSE)
        t = plan_bits(trunk_cost, trunk_size, mean_bits=args.trunk_mean_bits,
                      widths=trunk_widths, error=GAUSSIAN_NMSE)
        return e, t, {**e, **t}

    def summarize(e, t, label):
        eerr = sum(expert_cost[k] * GAUSSIAN_NMSE[e[k]] for k in e)
        terr = sum(trunk_cost[k] * GAUSSIAN_NMSE[t[k]] for k in t)
        ebits = sum(expert_size[k] * e[k] for k in e) / sum(expert_size.values())
        tbits = sum(trunk_size[k] * t[k] for k in t) / sum(trunk_size.values())
        expert_bytes = sum(stq_bytes((1024, 2048) if expert_size[k] == 1024 * 2048 else (2048, 512), e[k])
                           for k in e)
        trunk_bytes = 0
        id_shapes = {}
        # trunk shapes from converter geometry are fixed per artifact name; derive from size by
        # the known projection set below.
        shape_by_suffix = {
            "attention/query": (4096, 2048), "attention/gate": (4096, 2048),
            "attention/key": (512, 2048), "attention/value": (512, 2048),
            "attention/output": (2048, 4096),
            "indexer/query": (512, 2048), "indexer/key": (128, 2048),
            "gdn/query": (2048, 2048), "gdn/key": (2048, 2048),
            "gdn/value": (4096, 2048), "gdn/z": (4096, 2048),
            "gdn/output": (2048, 4096),
            "moe/shared/gate": (512, 2048), "moe/shared/up": (512, 2048),
            "moe/shared/down": (2048, 512),
            "ple/key": (8192, 2048), "ple/value": (2048, 2048),
        }
        for k, bits in t.items():
            suffix = k.split("text/layers/", 1)[1].split("/", 1)[1]
            shape = shape_by_suffix[suffix]
            assert shape[0] * shape[1] == trunk_size[k], (k, shape, trunk_size[k])
            trunk_bytes += stq_bytes(shape, bits)
        dist = Counter(e.values())
        print(f"{label:22s} e_mean={ebits:5.3f} t_mean={tbits:5.3f} "
              f"e_err={eerr:.4g} t_err={terr:.4g} "
              f"e_payload={expert_bytes / 2**30:6.2f} GiB t_payload={trunk_bytes / 2**30:5.2f} GiB "
              f"e_widths={dict(sorted(dist.items()))}")
        return eerr, expert_bytes

    if args.report:
        uniform_err = sum(expert_cost.values()) * GAUSSIAN_NMSE[3.0]
        uniform_bytes = sum(stq_bytes((1024, 2048) if expert_size[k] == 1024 * 2048 else (2048, 512),
                                      3.0) for k in expert_cost)
        print(f"{'uniform 3.0':22s} e_mean=3.000 e_err={uniform_err:.4g} "
              f"e_payload={uniform_bytes / 2**30:6.2f} GiB")
        for mean in (2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5):
            try:
                e, t, _ = plan(mean)
                summarize(e, t, f"plan mean {mean}")
            except Exception as error:
                print(f"plan mean {mean}: {error}")
        return

    e, t, allocation = plan(args.expert_mean_bits)
    summarize(e, t, f"mean {args.expert_mean_bits}")
    if args.out_allocation:
        Path(args.out_allocation).write_text(json.dumps(
            {k: float(v) for k, v in sorted(allocation.items())}, indent=1, sort_keys=True))
        print(f"wrote {args.out_allocation}: {len(e)} expert banks, {len(t)} trunk matrices")


if __name__ == "__main__":
    main()
