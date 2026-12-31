#!/usr/bin/env python3
"""Replace whole tensor bindings in a NInfer artifact without changing other weights.

Adapted from tools/artifact/pack.py::repack and the donor-object writer pattern in
scripts/aw2-nemochonk/nemochonk-opt/stq-frontier/mix.py at Mac combined 854fc8542.
Donor GGUF bytes stay encoded; BF16 safetensors bytes stay direct. No value is
quantized, dequantized or expanded here.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import dataclasses
import hashlib
import json
from math import prod
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.pack import _digest, _spec, plan_storage
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, TensorObject, TensorSpec, binding_parts, plan_objects
from tools.artifact.writer import ArtifactWriter
from tools.convert.sources.safetensors import SafetensorsSource

CHUNK = 8 << 20


def _full_object(artifact: Artifact, binding: str):
    objects = {obj.id: obj for obj in artifact.objects}
    parts = binding_parts(artifact.directory.bindings[binding], objects, binding)
    if len(parts) != 1:
        raise ArtifactError(f"{binding}: expected one whole stored object, got {parts}")
    oid, begin, end = parts[0]
    obj = artifact.object(oid)
    if begin != 0 or end != prod(obj.shape):
        raise ArtifactError(f"{binding}: partial object ranges are not supported")
    owners = set()
    for other, value in artifact.directory.bindings.items():
        for other_id, _, _ in binding_parts(value, objects, other):
            if other_id == oid:
                owners.add(other)
    if owners != {binding}:
        raise ArtifactError(f"{binding}: {oid} is shared by {sorted(owners)}")
    return obj


def _hash_chunks(chunks) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def _checked(chunks, expected: str, label: str):
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
        yield chunk
    if digest.hexdigest() != expected:
        raise ArtifactError(f"{label}: SHA-256 changed between planning and writing")


def _hash_map(artifact: Artifact) -> dict[str, str]:
    if not artifact.hashes:
        return {}
    return {
        obj.id: artifact.hashes[64 + 32 * i : 96 + 32 * i].hex()
        for i, obj in enumerate(artifact.objects)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--donor", action="append", default=[], metavar="BINDING=ARTIFACT",
                        help="copy the same whole binding's encoded object from this artifact")
    parser.add_argument("--bf16", action="append", default=[], metavar="BINDING=FILE:TENSOR",
                        help="copy a BF16 safetensors tensor into contiguous_le_v1")
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)

    requested = {}
    for kind, values in (("donor", args.donor), ("bf16", args.bf16)):
        for value in values:
            binding, separator, source = value.partition("=")
            if not separator or not binding or not source or binding in requested:
                raise ValueError(f"invalid or duplicate replacement {value!r}")
            requested[binding] = (kind, source)
    if not requested:
        parser.error("at least one --donor or --bf16 replacement is required")

    with ExitStack() as stack:
        base = stack.enter_context(Artifact(args.base))
        if not base.hashes:
            raise ArtifactError("targeted repack requires the v4 per-object hashes")
        directory = base.directory
        replacements = {}
        records = []
        for binding, (kind, source) in sorted(requested.items()):
            target = _full_object(base, binding)
            if kind == "donor":
                donor = stack.enter_context(Artifact(source))
                obj = _full_object(donor, binding)
                if obj.shape != target.shape:
                    raise ArtifactError(f"{binding}: donor shape {obj.shape} != {target.shape}")
                if not isinstance(target, TensorObject) or not isinstance(obj, TensorObject):
                    raise ArtifactError(f"{binding}: donor and target object kinds differ")
                spec = dataclasses.replace(_spec(obj), id=target.id)
                index = next(i for i, item in enumerate(donor.objects) if item.id == obj.id)
                chunks = lambda donor=donor, obj=obj, index=index: _digest(
                    donor, index, donor.iter_object(obj.id))
                record = {
                    "binding": binding, "kind": "artifact", "path": str(donor.path),
                    "artifact_id": donor.artifact_id.hex(), "object": obj.id,
                    "format": obj.format, "layout": obj.layout,
                }
            else:
                file_name, separator, tensor = source.rpartition(":")
                if not separator or not file_name or not tensor:
                    raise ValueError(f"--bf16 expects FILE:TENSOR, got {source!r}")
                store = stack.enter_context(SafetensorsSource(file_name))
                info = store.describe(tensor)
                if info.dtype != "BF16" or info.shape != target.shape:
                    raise ArtifactError(
                        f"{binding}: {tensor} is {info.dtype} {info.shape}, expected BF16 {target.shape}")
                if info.bytes != prod(info.shape) * 2:
                    raise ArtifactError(f"{binding}: {tensor} has invalid BF16 byte count")
                spec = TensorSpec(target.id, target.shape, "bf16", "contiguous_le_v1")

                def chunks(info=info):
                    with info.file.open("rb", buffering=0) as handle:
                        handle.seek(info.offset)
                        left = info.bytes
                        while left:
                            wanted = min(left, CHUNK)
                            data = handle.read(wanted)
                            if len(data) != wanted:
                                raise ArtifactError(f"{info.file}: short read at {handle.tell()}")
                            left -= len(data)
                            yield data

                record = {
                    "binding": binding, "kind": "bf16-safetensors", "path": str(info.file),
                    "tensor": tensor, "format": "bf16", "layout": "contiguous_le_v1",
                }
            record.update({
                "target_object": target.id, "shape": list(target.shape),
                "bytes": obj.bytes if kind == "donor" else prod(target.shape) * 2,
                "sha256": _hash_chunks(chunks()),
            })
            replacements[target.id] = (spec, chunks, record["sha256"], binding)
            records.append(record)

        specs = []
        for obj in base.objects:
            replacement = replacements.get(obj.id)
            specs.append(replacement[0] if replacement else _spec(obj))
        planned = plan_objects(specs)
        storage = plan_storage(directory, planned)

        uses = []
        replaced_bindings = set(requested)
        for use in directory.uses:
            if use.get("parameter") not in replaced_bindings:
                uses.append(dict(use))
        for binding, (kind, source) in sorted(requested.items()):
            target = _full_object(base, binding)
            _, _, _, _ = replacements[target.id]
            if kind == "donor":
                donor = stack.enter_context(Artifact(source))
                uses.extend(dict(u) for u in donor.directory.uses if u.get("parameter") == binding)
            else:
                uses.extend(dict(u, activation_policy="A16Only")
                            for u in directory.uses if u.get("parameter") == binding)

        script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        provenance = dict(directory.provenance)
        provenance["targeted_repack"] = {
            "base": {"path": str(base.path), "artifact_id": base.artifact_id.hex()},
            "script_sha256": script_sha256,
            "replacements": records,
        }
        metadata = dict(directory.metadata, name=args.name)
        base_hashes = _hash_map(base)
        expected_hashes = dict(base_hashes)
        for oid, (_, _, digest, _) in replacements.items():
            expected_hashes[oid] = digest

        with ArtifactWriter(
            args.out, specs, components=directory.components, bindings=directory.bindings,
            uses=uses, metadata=metadata, provenance=provenance,
            version=base.version, storage=storage, profile=base.profile,
        ) as writer:
            for i, obj in enumerate(base.objects):
                replacement = replacements.get(obj.id)
                if replacement is None:
                    chunks = base.iter_object(obj.id)
                    writer.write_object(obj.id, _digest(base, i, chunks) if base.hashes else chunks)
                else:
                    _, chunks, digest, binding = replacement
                    writer.write_object(obj.id, _checked(chunks(), digest, binding))
            artifact_id = writer.artifact_id.hex()

        with Artifact(args.out) as result:
            actual_hashes = _hash_map(result)
            if actual_hashes != expected_hashes:
                changed = [oid for oid in expected_hashes if actual_hashes.get(oid) != expected_hashes[oid]]
                raise ArtifactError(f"output object hash mismatch: {changed[:8]}")
            result_id = result.artifact_id.hex()
            if result_id != artifact_id:
                raise ArtifactError("writer and reader artifact IDs differ")
            unchanged = sum(
                actual_hashes.get(obj.id) == base_hashes.get(obj.id)
                for obj in base.objects if obj.id not in replacements
            )
            report = {
                "output": str(args.out), "artifact_id": result_id,
                "base": {"path": str(base.path), "artifact_id": base.artifact_id.hex()},
                "name": args.name, "objects": len(base.objects),
                "script_sha256": script_sha256,
                "unchanged_object_hashes_verified": unchanged,
                "replacement_hashes_verified": len(replacements),
                "replacements": records,
            }
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
