#!/usr/bin/env python3
"""Validate Hy4 packed extent geometry and identities without changing the artifact."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from tools.artifact.layouts import align_up
from tools.artifact.pack import _spec, plan_storage, verify
from tools.artifact.reader import Artifact
from tools.artifact.schema import plan_objects


def load_order(path):
    if path is None:
        return None
    order = json.loads(path.read_text())
    if not isinstance(order, dict):
        raise ValueError("order must be a layer-prefix to expert-list object")
    return order


def validate_records(artifact, storage, order):
    config = artifact.directory.components["text"]["config"]
    experts = int(config["n_routed_experts"])
    intermediate = int(config["moe_intermediate_size"])
    latent = int(config["routed_expert_hidden_size"])
    dense = int(config["first_k_dense_replace"])
    layers = int(config["num_hidden_layers"]) - dense
    if order is not None and len(order) != layers:
        raise ValueError(f"order has {len(order)} layers, expected {layers}")
    checked = 0
    adjacencies = 0
    samples = []
    geometry_classes = {}
    for trace_layer in range(layers):
        layer = trace_layer + dense
        prefix = f"text/layers/{layer}/moe"
        gate = artifact.by_id[artifact.directory.bindings[prefix + "/gate_up"]["object"]]
        down = artifact.by_id[artifact.directory.bindings[prefix + "/down"]["object"]]
        gate_row_bytes = gate.bytes // gate.shape[0]
        down_row_bytes = down.bytes // down.shape[0]
        gate_size = 2 * intermediate * gate_row_bytes
        down_size = latent * down_row_bytes
        current_record_bytes = gate_size + down_size
        current_stride = align_up(current_record_bytes, 4096)
        geometry = (gate.format, down.format, gate_row_bytes, down_row_bytes,
                    gate_size, down_size, current_stride)
        geometry_classes[geometry] = geometry_classes.get(geometry, 0) + 1
        selected = list(range(experts)) if order is None else order[prefix]
        if sorted(selected) != list(range(experts)):
            raise ValueError(f"invalid expert permutation at {prefix}")
        physical = []
        for expert in selected:
            gate_logical = gate.offset + expert * gate_size
            down_logical = down.offset + expert * down_size
            gate_ranges = list(storage.ranges(gate_logical, gate_size))
            down_ranges = list(storage.ranges(down_logical, down_size))
            if len(gate_ranges) != 1 or len(down_ranges) != 1:
                raise ValueError(f"split logical expert blob at {prefix} expert {expert}")
            gate_physical, gate_bytes, _ = gate_ranges[0]
            down_physical, down_bytes, _ = down_ranges[0]
            if gate_bytes != gate_size or down_bytes != down_size:
                raise ValueError(f"wrong expert range size at {prefix} expert {expert}")
            if gate_physical % 4096 or down_physical % 256:
                raise ValueError(f"misaligned expert record at {prefix} expert {expert}")
            if down_physical != gate_physical + gate_size:
                raise ValueError(f"noncontiguous gate/up/down record at {prefix} expert {expert}")
            physical.append(gate_physical)
            if layer == 1 and expert < 2:
                samples.append({"layer": layer, "expert": expert,
                                "gate_logical": gate_logical, "gate_physical": gate_physical,
                                "gate_bytes": gate_size, "down_logical": down_logical,
                                "down_physical": down_physical, "down_bytes": down_size})
            checked += 1
        for left, right in zip(physical, physical[1:]):
            if right - left != current_stride:
                raise ValueError(
                    f"order/stride mismatch at {prefix}: {right - left} != {current_stride}")
            adjacencies += 1
    geometry_report = [
        {"gate_format": key[0], "down_format": key[1], "gate_row_bytes": key[2],
         "down_row_bytes": key[3], "gate_bytes": key[4], "down_bytes": key[5],
         "record_bytes": key[4] + key[5], "record_stride": key[6], "layers": count}
        for key, count in sorted(geometry_classes.items())
    ]
    return {
        "checked_experts": checked,
        "checked_order_adjacencies": adjacencies,
        "geometry_classes": geometry_report,
        "extent_count": len(storage.extents),
        "logical_bytes": storage.logical_bytes,
        "physical_bytes": storage.physical_bytes,
        "padding_bytes": storage.physical_bytes - storage.logical_bytes,
        "samples": samples,
    }


def identity_report(original, packed):
    if original is None:
        return {}
    if original.artifact_id == packed.artifact_id:
        raise ValueError("repack did not assign a fresh file-set ID")
    if original.hashes[:32] != packed.hashes[:32]:
        raise ValueError("logical model identity changed")
    if original.hashes[64:] != packed.hashes[64:]:
        raise ValueError("one or more logical object digests changed")
    if original.hashes[32:64] == packed.hashes[32:64]:
        raise ValueError("layout identity did not change after repacking")
    if [(o.id, o.offset, o.bytes) for o in original.objects] != [
            (o.id, o.offset, o.bytes) for o in packed.objects]:
        raise ValueError("logical object offsets or sizes changed")
    if original.directory.bindings != packed.directory.bindings:
        raise ValueError("logical bindings changed")
    if original.directory.uses != packed.directory.uses:
        raise ValueError("logical uses changed")
    return {
        "original_artifact_id": original.artifact_id.hex(),
        "packed_artifact_id": packed.artifact_id.hex(),
        "model_identity_sha256": packed.hashes[:32].hex(),
        "original_layout_identity_sha256": original.hashes[32:64].hex(),
        "packed_layout_identity_sha256": packed.hashes[32:64].hex(),
        "object_digests_identical": True,
        "logical_offsets_bindings_uses_identical": True,
        "embedded_expert_pack_provenance": packed.directory.provenance.get("expert_pack"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-payload", action="store_true")
    args = parser.parse_args()
    order = load_order(args.order)
    with ExitStack() as stack:
        artifact = stack.enter_context(Artifact(args.artifact))
        original = (stack.enter_context(Artifact(args.original))
                    if args.original else None)
        if args.action == "plan":
            specs = [_spec(obj) for obj in artifact.objects]
            storage = plan_storage(artifact.directory, plan_objects(specs),
                                   group=True, order=order)
        else:
            storage = artifact.storage
        report = {
            "action": args.action,
            "artifact": str(args.artifact),
            "artifact_id": artifact.artifact_id.hex(),
            "geometry": validate_records(artifact, storage, order),
            "identity": identity_report(original, artifact),
            "payload_verified": False,
        }
        if args.verify_payload:
            verify(artifact)
            report["payload_verified"] = True
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
