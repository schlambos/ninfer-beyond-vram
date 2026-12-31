#!/usr/bin/env python3
"""Sensitivity-guided mixed-width OrbitQuant STQ plan for Agnes 3.1 Pro's routed experts.

Reads only the calibration split's pass-1 statistics (routing counts, per-expert activation energy
through the gate/up and down projections, the block's output energy and the structural weight
energies) and allocates one STQ width per (stored layer, expert, projection) with
`orbitquant.calibration.bits.plan_bits` — the same allocator the Xing4.1-Flash plan used.

Rare experts are distinguished from unimportant ones: routing frequency is smoothed toward the
uniform rate with an Empirical-Bayes prior and multiplied exactly once, and a rarely selected
expert's conditional sensitivity shrinks toward a structural prior (its weight energy relative to
the layer's median) rather than toward zero. The evaluation split never reaches this file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

NUM_EXPERTS = 512
TOP_K = 10
HIDDEN = 2560
INTER = 640
GU_PARAMS = 2 * INTER * HIDDEN
DN_PARAMS = HIDDEN * INTER
WIDTHS = (1.5, 1.75, 2, 2.5, 3, 4, 5)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mean-bits", type=float, default=3.0)
    parser.add_argument("--prior-strength", type=float, default=0.20)
    parser.add_argument("--rare-max-boost", type=float, default=0.25)
    parser.add_argument("--layer-gamma", type=float, default=0.75)
    parser.add_argument("--lowest-share", type=float, default=0.35)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from orbitquant.calibration.bits import expected_error, plan_bits
    from orbitquant.codebooks.stq import GAUSSIAN_NMSE

    stats = json.loads(args.stats.read_text())
    layers = sorted(int(layer) for layer in stats)
    f_uniform = TOP_K / NUM_EXPERTS

    prepared = {}
    for layer in layers:
        record = stats[str(layer)]
        experts = record["experts"]
        tokens = max(1, int(record["cal_tokens"]))
        out_sq_mean = max(1e-12, float(record["out_sq_sum"]) / tokens)
        energy = record["weight_energy"]
        entries = []
        for expert in range(NUM_EXPERTS):
            entry = experts.get(str(expert))
            count = int(entry["count"]) if entry else 0
            jg = float(entry["w2_x2_jg2"]) if entry else 0.0
            ju = float(entry["w2_x2_ju2"]) if entry else 0.0
            m2 = float(entry["w2_m2"]) if entry else 0.0
            tail = float(entry["max_token"]) if entry else 0.0
            cond_gu = (jg * energy["gate"][expert] + ju * energy["up"][expert]) / (
                HIDDEN * out_sq_mean * tokens)
            cond_dn = (m2 * energy["down"][expert]) / (INTER * out_sq_mean * tokens)
            max_gu = tail * energy["gate"][expert] / (HIDDEN * out_sq_mean)
            max_dn = tail * energy["down"][expert] / (INTER * out_sq_mean)
            entries.append({"count": count, "cond_gu": cond_gu, "cond_dn": cond_dn,
                            "max_gu": max_gu, "max_dn": max_dn,
                            "frob_gu": energy["gate"][expert] + energy["up"][expert],
                            "frob_dn": energy["down"][expert]})
        prepared[layer] = {"tokens": tokens, "entries": entries}

    totals = {layer: sum(entry["cond_gu"] * entry["count"] + entry["cond_dn"] * entry["count"]
                         for entry in record["entries"]) for layer, record in prepared.items()}
    median_total = statistics.median(totals.values()) if totals else 1.0

    costs: dict[str, float] = {}
    sizes: dict[str, int] = {}
    profile_counts = []
    for layer in layers:
        record = prepared[layer]
        tokens = record["tokens"]
        alpha = args.prior_strength * tokens
        scale = (totals[layer] / max(median_total, 1e-15)) ** (args.layer_gamma - 1.0)
        profile_counts.append([entry["count"] for entry in record["entries"]])
        for projection, params in (("gate_up", GU_PARAMS), ("down", DN_PARAMS)):
            cond_key = "cond_gu" if projection == "gate_up" else "cond_dn"
            max_key = "max_gu" if projection == "gate_up" else "max_dn"
            frob_key = "frob_gu" if projection == "gate_up" else "frob_dn"
            observed = [entry[cond_key] for entry in record["entries"] if entry["count"] > 0]
            median_cond = statistics.median(observed) if observed else 1e-6
            median_frob = statistics.median(entry[frob_key] for entry in record["entries"])
            for expert, entry in enumerate(record["entries"]):
                count = entry["count"]
                frob_ratio = max(0.25, min(4.0, entry[frob_key] / max(median_frob, 1e-12)))
                prior_cond = median_cond * frob_ratio
                if count == 0:
                    cond_est = prior_cond
                    max_est = prior_cond
                else:
                    cond_est = (count * entry[cond_key] + 4.0 * prior_cond) / (count + 4.0)
                    max_est = entry[max_key]
                f_eff = (count + alpha * f_uniform) / (tokens + alpha)
                harm = (f_eff * cond_est + args.rare_max_boost * f_uniform * 0.25 * max_est) * scale
                key = f"L{layer:02d}/E{expert:03d}/{projection}"
                costs[key] = max(harm, 1e-15)
                sizes[key] = params

    assignment = plan_bits(costs, sizes, mean_bits=args.mean_bits, widths=WIDTHS,
                           error=GAUSSIAN_NMSE, lowest_share=args.lowest_share)

    plan_layers = {}
    histogram = Counter()
    routed_bytes = 0
    weighted_bits = 0.0
    total_params = 0
    for layer in layers:
        gate_up = [assignment[f"L{layer:02d}/E{expert:03d}/gate_up"] for expert in range(NUM_EXPERTS)]
        down = [assignment[f"L{layer:02d}/E{expert:03d}/down"] for expert in range(NUM_EXPERTS)]
        histogram.update(gate_up)
        histogram.update(down)
        layer_bytes = 0
        for expert in range(NUM_EXPERTS):
            layer_bytes += (int(round(GU_PARAMS * gate_up[expert] / 8)) + 2 * INTER * 2
                            + int(round(DN_PARAMS * down[expert] / 8)) + HIDDEN * 2)
            weighted_bits += gate_up[expert] * GU_PARAMS + down[expert] * DN_PARAMS
        total_params += NUM_EXPERTS * (GU_PARAMS + DN_PARAMS)
        routed_bytes += layer_bytes
        plan_layers[str(layer)] = {
            "gate_up_widths": gate_up,
            "down_widths": down,
            "gate_up_mean_bits": sum(gate_up) / NUM_EXPERTS,
            "down_mean_bits": sum(down) / NUM_EXPERTS,
            "gate_up_hist": {str(k): v for k, v in sorted(Counter(gate_up).items())},
            "down_hist": {str(k): v for k, v in sorted(Counter(down).items())},
            "routed_bytes": layer_bytes,
        }

    uniform = {key: args.mean_bits for key in costs}
    summary = {
        "method": "orbitquant.calibration.bits.plan_bits with Empirical-Bayes frequency smoothing",
        "mean_bits_target": args.mean_bits,
        "mean_bits_actual": weighted_bits / max(1, total_params),
        "widths": list(WIDTHS),
        "histogram": {str(k): v for k, v in sorted(histogram.items())},
        "routed_bytes": routed_bytes,
        "routed_params": total_params,
        "expected_error_mixed": expected_error(costs, assignment),
        "expected_error_uniform": expected_error(costs, uniform, error=GAUSSIAN_NMSE),
        "prior_strength": args.prior_strength,
        "rare_max_boost": args.rare_max_boost,
        "layer_gamma": args.layer_gamma,
        "lowest_share": args.lowest_share,
        "calibration_tokens": {str(layer): prepared[layer]["tokens"] for layer in layers},
        "profile_counts": profile_counts,
    }
    args.out.write_text(json.dumps({"layers": plan_layers, "summary": summary}))
    print(f"planned {len(layers)} stored layers: mean {summary['mean_bits_actual']:.4f} bits, "
          f"{routed_bytes / 2 ** 30:.2f} GiB of routed experts", flush=True)
    print("width histogram:", summary["histogram"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
