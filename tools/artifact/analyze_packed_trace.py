#!/usr/bin/env python3
"""Attribute packed SQE records to expert roles and check gate/up versus down drive placement."""

import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

from tools.artifact.reader import Artifact

RECORD = struct.Struct("<9Qq")
FIELDS = ("tag", "offset", "submitted_ns", "completed_ns", "device", "length",
          "file", "group", "queue_id", "result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--drive", action="append", default=[], metavar="NAME=DEVICE")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    drive_names = {}
    for item in args.drive:
        name, separator, device = item.partition("=")
        if not separator or not device.isdigit():
            parser.error(f"invalid --drive {item!r}")
        drive_names[int(device)] = name
    order = json.loads(args.order.read_text()) if args.order else None

    with Artifact(args.artifact) as artifact:
        config = artifact.directory.components["text"]["config"]
        experts = int(config["n_routed_experts"])
        intermediate = int(config["moe_intermediate_size"])
        latent = int(config["routed_expert_hidden_size"])
        dense = int(config["first_k_dense_replace"])
        layers = int(config["num_hidden_layers"]) - dense
        payload_offset = artifact.payload_offset
        storage = artifact.storage
        role_at = {}
        pair_offsets = {}
        for trace_layer in range(layers):
            layer = trace_layer + dense
            prefix = f"text/layers/{layer}/moe"
            gate = artifact.by_id[artifact.directory.bindings[prefix + "/gate_up"]["object"]]
            down = artifact.by_id[artifact.directory.bindings[prefix + "/down"]["object"]]
            gate_row_bytes = gate.bytes // gate.shape[0]
            down_row_bytes = down.bytes // down.shape[0]
            gate_size = 2 * intermediate * gate_row_bytes
            down_size = latent * down_row_bytes
            selected = list(range(experts)) if order is None else order[prefix]
            for expert in selected:
                gate_logical = gate.offset + expert * gate_size
                down_logical = down.offset + expert * down_size
                gate_ranges = list(storage.ranges(gate_logical, gate_size))
                down_ranges = list(storage.ranges(down_logical, down_size))
                if len(gate_ranges) != 1 or len(down_ranges) != 1:
                    raise ValueError(f"split packed role at {prefix} expert {expert}")
                gate_offset = payload_offset + gate_ranges[0][0]
                down_offset = payload_offset + down_ranges[0][0]
                role_at[gate_offset] = (layer, expert, "gate_up")
                role_at[down_offset] = (layer, expert, "down")
                pair_offsets[(layer, expert)] = (gate_offset, down_offset)

    meta_path = Path(str(args.trace) + ".files")
    files = {}
    for line in meta_path.read_text().splitlines():
        queue_id, file_id, device, path = line.split(" ", 3)
        files[(int(queue_id), int(file_id))] = {"device": int(device), "path": path}
    raw = args.trace.read_bytes()
    if len(raw) % RECORD.size:
        raise ValueError("truncated SQE trace")
    records = [dict(zip(FIELDS, values)) for values in RECORD.iter_unpack(raw)]

    by_expert = defaultdict(lambda: defaultdict(list))
    unmapped = Counter()
    mapped_devices = Counter()
    for record in records:
        role = role_at.get(record["offset"])
        if role is None:
            unmapped["records"] += 1
            unmapped["bytes"] += record["length"]
            continue
        layer, expert, role_name = role
        device = drive_names.get(record["device"], f"device_{record['device']}")
        record["drive"] = device
        record["layer"] = layer
        record["expert"] = expert
        record["role"] = role_name
        by_expert[(layer, expert)][role_name].append(record)
        mapped_devices[(role_name, device)] += 1

    pair_report = Counter()
    mismatches = []
    for (layer, expert), roles in sorted(by_expert.items()):
        gate = roles.get("gate_up", [])
        down = roles.get("down", [])
        if not gate or not down:
            pair_report["unpaired_experts"] += 1
            continue
        pair_report["paired_experts"] += 1
        if len(gate) == 1 and len(down) == 1:
            pair_report["single_read_pairs"] += 1
            if gate[0]["drive"] == down[0]["drive"]:
                pair_report["single_read_concordant"] += 1
            else:
                pair_report["single_read_mismatch"] += 1
                if len(mismatches) < 20:
                    mismatches.append({"layer": layer, "expert": expert,
                                       "gate_drive": gate[0]["drive"],
                                       "down_drive": down[0]["drive"],
                                       "gate_offset": gate[0]["offset"],
                                       "down_offset": down[0]["offset"]})
        gate_drives = {record["drive"] for record in gate}
        down_drives = {record["drive"] for record in down}
        if len(gate_drives) == 1 and len(down_drives) == 1 and gate_drives == down_drives:
            pair_report["single_device_set_concordant"] += 1
        elif gate_drives != down_drives:
            pair_report["device_set_mismatch"] += 1
            if len(mismatches) < 20:
                mismatches.append({"layer": layer, "expert": expert,
                                   "gate_drives": sorted(gate_drives),
                                   "down_drives": sorted(down_drives)})
        else:
            pair_report["mixed_device_sets"] += 1

    report = {
        "artifact": str(args.artifact),
        "artifact_id": artifact.artifact_id.hex(),
        "trace": str(args.trace),
        "records": len(records),
        "mapped_records": sum(len(records) for roles in by_expert.values()
                              for records in roles.values()),
        "unmapped": dict(unmapped),
        "mapped_devices": [
            {"role": role, "drive": drive, "count": count}
            for (role, drive), count in sorted(mapped_devices.items())
        ],
        "pairs": dict(pair_report),
        "mismatch_examples": mismatches,
        "files": [
            {"queue_id": queue_id, "file": file_id, **metadata,
             "drive": drive_names.get(metadata["device"], f"device_{metadata['device']}")}
            for (queue_id, file_id), metadata in sorted(files.items())
        ],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
