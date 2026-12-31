"""Weight-space STQ sensitivity of Agnes 3.1 Flash's routed experts, and a bit allocation.

    python scripts/agnes31/sensitivity.py OUT.json [--samples 4] [--budget-bits 3.0]

For every layer of the model (layers 20-27 are the same stored bytes as 16-19 and are measured
once, as the three visits to them share one copy) the script reads a few experts, encodes them
at several STQ widths in the RPBH basis the conversion uses, and records the relative
reconstruction error of each width. It then spends a byte budget greedily: the layer whose next
width step removes the most error per byte goes first, until the average width reaches the
budget.

The error is weight-space, not activation-weighted: a BF16 forward pass of this checkpoint does
not fit on G7, so no Hessian or routing evidence enters the allocation. The output records the
measured curves so the allocation can be read against them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
from tools.convert.orbitquant import _rotated, input_basis  # noqa: E402
from tools.convert.sources.hf_remote import RemoteSafetensorsSource  # noqa: E402

REPO = "Agnes-AI/Agnes-3.1-Flash"
REVISION = "1dee682a8f3fd044fe6fc58c4306cb39124db1e5"
ROOT = "/home/matt/ninfer-lab/models/agnes31/src"
WIDTHS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
SHARED = {20: 16, 21: 17, 22: 18, 23: 19, 24: 16, 25: 17, 26: 18, 27: 19}
# Layers whose bytes are stored once; the executed visits of each.
VISITS = {layer: 3 for layer in range(16, 20)}


def relative_error(rows: torch.Tensor, bits: float, permutation, signs, device) -> float:
    from orbitquant.codebooks.stq import decode_stq
    from orbitquant.trellis import encode_stq

    rotated = _rotated(rows.to(device, torch.float32), permutation.long(), signs)
    scale = rotated.norm(dim=1).clamp_min(1e-10) * rotated.shape[1] ** -0.5
    tiles = encode_stq(rotated / scale[:, None], bits=bits)
    codes = decode_stq(tiles, bits=bits, out_features=rows.shape[0],
                       in_features=rows.shape[1]).to(torch.float32)
    energy = (codes * codes).sum(1)
    fit = (codes * rotated).sum(1) / energy.clamp_min(1e-10)
    norms = torch.where(fit > 0, fit, scale) * rotated.shape[1] ** 0.5
    rebuilt = codes * norms[:, None] * rotated.shape[1] ** -0.5
    return float((rebuilt - rotated).norm() / rotated.norm())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--budget-bits", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from orbitquant import OrbitQuantConfig

    config = OrbitQuantConfig(activation_quantizer="absmax_int8", activation_bits=8)
    device = torch.device(args.device)
    basis = {}
    for width in (2048, 512):
        tables = input_basis(config, width)
        basis[width] = (
            torch.from_numpy(
                __import__("numpy").frombuffer(tables["rpbh_permutation"].data, dtype="<i4")
                .reshape(tables["rpbh_permutation"].shape).copy()
            ).to(device),
            torch.from_numpy(
                __import__("numpy").frombuffer(tables["rpbh_signs"].data, dtype="i1")
                .reshape(tables["rpbh_signs"].shape).copy()
            ).to(device),
        )

    store = RemoteSafetensorsSource(REPO, REVISION, ROOT, cache_bytes=6 << 30)
    experts = 256
    picks = [round(i * (experts - 1) / max(1, args.samples - 1)) for i in range(args.samples)]

    measured = {}
    layers = sorted(set(range(48)) - set(SHARED))
    for layer in layers:
        for role, prefix, width in (("gate_up", "mlp.experts.gate_up_proj", 2048),
                                    ("down", "mlp.experts.down_proj", 512)):
            errors = {bits: 0.0 for bits in WIDTHS}
            for expert in picks:
                name = f"model.language_model.layers.{layer}.{prefix}"
                info = store.describe(name)
                per_expert = info.bytes // experts
                begin = info.offset + expert * per_expert
                raw = store._read(store.weight_map[name], begin, begin + per_expert)
                rows = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, width)
                permutation, signs = basis[width]
                for bits in WIDTHS:
                    errors[bits] += relative_error(rows, bits, permutation, signs, device)
                del rows
            measured[f"text/layers/{layer}/moe/experts/{role}"] = {
                "bits": {f"{bits:g}": errors[bits] / len(picks) for bits in WIDTHS},
                "weights": per_expert * experts // 2,
                "visits": VISITS.get(layer, 1),
            }
            print(f"layer {layer:2d} {role:8s} "
                  + " ".join(f"{bits:g}:{errors[bits] / len(picks):.4f}" for bits in WIDTHS),
                  flush=True)

    # The greedy allocation over the layers that own stored bytes.
    names = sorted(measured)
    chosen = {name: WIDTHS[0] for name in names}
    total = sum(measured[name]["weights"] for name in names)
    budget = total * args.budget_bits

    def bytes_of(name: str, bits: float) -> float:
        return measured[name]["weights"] * bits

    while True:
        spent = sum(bytes_of(name, chosen[name]) for name in names)
        best, best_gain = None, 0.0
        for name in names:
            index = WIDTHS.index(chosen[name])
            if index + 1 >= len(WIDTHS):
                continue
            higher = WIDTHS[index + 1]
            extra = bytes_of(name, higher) - bytes_of(name, chosen[name])
            current = measured[name]["bits"][f"{chosen[name]:g}"]
            better = measured[name]["bits"][f"{higher:g}"]
            # Error energy removed, per extra byte, weighted by how often the bytes are read.
            gain = measured[name]["visits"] * (current ** 2 - better ** 2) * \
                measured[name]["weights"] / extra
            if gain > best_gain:
                best, best_gain = name, gain
        if best is None or spent + (bytes_of(best, WIDTHS[WIDTHS.index(chosen[best]) + 1])
                                    - bytes_of(best, chosen[best])) > budget:
            break
        chosen[best] = WIDTHS[WIDTHS.index(chosen[best]) + 1]

    allocation = {name: chosen[name] for name in names}
    for layer, target in SHARED.items():
        for role in ("gate_up", "down"):
            allocation[f"text/layers/{layer}/moe/experts/{role}"] = \
                allocation[f"text/layers/{target}/moe/experts/{role}"]
    args.out.write_text(json.dumps(allocation, indent=1, sort_keys=True))
    print(f"wrote {args.out}", flush=True)
    for name in names:
        print(f"  {name}: {chosen[name]:g} bits", flush=True)


if __name__ == "__main__":
    main()
