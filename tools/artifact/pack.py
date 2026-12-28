"""Repack encoded NInfer weights or verify a package without a GPU."""

# Hy4 stacked-bank packing adapts the SGLang Expert Pack builder approach at 81c9f837f
# (Apache-2.0; see LICENSE-sglang-expert-pack). Changes are Hy4 gate_up/down bank slicing,
# route-derived order input, and embedded pack provenance. The NInfer v4 extent emitter is retained.

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from . import v4
from .cli import add_artifact_version
from .layouts import align_up, row_scale_geometry
from .reader import Artifact
from .schema import (
    ArtifactError,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
    binding_parts,
    plan_objects,
)
from .writer import DEFAULT_VERSION, ArtifactWriter


def _spec(obj):
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.id, obj.bytes, obj.encoding)
    return TensorSpec(obj.id, obj.shape, obj.format, obj.layout, obj.divisors)


def _hy4_bank_spans(name, binding, by_id, config):
    """Return (layer prefix, role, [(expert, logical start, bytes)]) for Hy4's stacked banks.

    Hy4 stores each expert's gate rows followed by its up rows in one gate_up object, then a
    separate down object. The combined gate_up span is intentional: StoredExpertBanks reads that
    same logical blob, so packing must not split it into additional runtime extents.
    """
    if config.get("model_type") != "hy4_flash":
        return None
    match = re.fullmatch(r"text/layers/(\d+)/moe/(gate_up|down)", name)
    if match is None:
        return None
    layer = int(match[1])
    role = match[2]
    dense = int(config["first_k_dense_replace"])
    if layer < dense or layer >= int(config["num_hidden_layers"]):
        raise ArtifactError(f"{name}: routed layer is outside the Hy4 model")
    parts = binding_parts(binding, by_id)
    if len(parts) != 1:
        raise ArtifactError(f"{name}: expected one stacked expert bank")
    oid, begin, end = parts[0]
    obj = by_id[oid]
    if obj.layout != "gguf_blocks_v1" or len(obj.shape) != 2:
        raise ArtifactError(f"{name}: Hy4 packing requires a two-dimensional GGUF bank")
    rows, width = obj.shape
    if not rows or obj.bytes % rows:
        raise ArtifactError(f"{name}: invalid stacked-bank row geometry")
    row_bytes = obj.bytes // rows
    experts = int(config["n_routed_experts"])
    intermediate = int(config["moe_intermediate_size"])
    latent = int(config["routed_expert_hidden_size"])
    if role == "gate_up":
        expected_shape = (experts * 2 * intermediate, latent)
        rows_per_expert = 2 * intermediate
    else:
        expected_shape = (experts * latent, intermediate)
        rows_per_expert = latent
    if (rows, width) != expected_shape:
        raise ArtifactError(
            f"{name}: shape {(rows, width)} != expected {expected_shape}")
    if begin != 0 or end != rows * width:
        raise ArtifactError(f"{name}: Hy4 packing requires the complete stacked bank")
    prefix = f"text/layers/{layer}/moe"
    spans = []
    for expert in range(experts):
        start = obj.offset + expert * rows_per_expert * row_bytes
        spans.append((expert, start, rows_per_expert * row_bytes))
    return prefix, role, spans


def plan_storage(directory, objects, *, group=False, pages=False, order=None):
    """Permute encoded row ranges and their scales. The logical bank and bindings stay intact."""
    if not group and not pages:
        return v4.Storage()
    by_id = {obj.id: obj for obj in objects}
    groups = defaultdict(dict)
    tables = {}
    for name, binding in directory.bindings.items():
        match = re.fullmatch(r"(.*/moe)/experts/(\d+)/(gate|up|down)", name)
        table = name in ("ngram/table", "engram/table")
        if group:
            hy4 = _hy4_bank_spans(
                name, binding, by_id, directory.components.get("text", {}).get("config", {}))
            if hy4 is not None:
                layer, role, spans = hy4
                for expert, start, size in spans:
                    groups[(layer, expert)][role] = [(start, size)]
                continue
        if not ((match and group) or (table and pages)):
            continue
        parts = binding_parts(binding, by_id)
        if len(parts) != 1:
            raise ArtifactError(f"{name}: expected one stored row range")
        oid, begin, end = parts[0]
        obj = by_id[oid]
        if len(obj.shape) != 2:
            raise ArtifactError(f"{name}: expected fixed-size rows")
        rows, width = obj.shape
        rb = obj.bytes // rows
        if begin % width or end % width:
            raise ArtifactError(f"{name}: incomplete row")
        if match and obj.layout == "row_scale_v1":
            geometry = row_scale_geometry(obj.format, obj.shape)
            codes = (obj.offset + begin, end - begin)
            scales = (
                obj.offset + geometry.scale_plane_offset + begin // width * 2,
                (end - begin) // width * 2,
            )
            groups[(match[1], int(match[2]))][match[3]] = [codes, scales]
            continue
        start, size = obj.offset + begin // width * rb, (end - begin) // width * rb
        if table:
            if (
                begin
                or size != obj.bytes
                or rb > 4096
                or obj.layout
                not in (
                    "gguf_blocks_v1",
                    "row_blocks_v1",
                    "row_interleaved_v1",
                    "contiguous_le_v1",
                )
            ):
                raise ArtifactError(f"{name}: expected a complete fixed-row table")
            tables[start] = (size, rb)
        else:
            if obj.layout != "gguf_blocks_v1":
                raise ArtifactError(
                    f"{name}: expert grouping requires GGUF or row-scaled FP8"
                )
            groups[(match[1], int(match[2]))][match[3]] = [(start, size)]
    if group and not groups:
        raise ArtifactError("no per-expert MoE bindings")
    if pages and not tables:
        raise ArtifactError("no n-gram or Engram table")
    # Keep unrelated objects in their original order. Emit each layer's
    # projections together when its first source bank appears.
    by_layer = defaultdict(list)
    for (layer, expert), parts in groups.items():
        roles = set(parts)
        if roles == {"gate", "up", "down"}:
            role_order = ("gate", "up", "down")
        elif roles == {"gate_up", "down"}:
            role_order = ("gate_up", "down")
        else:
            raise ArtifactError(f"{layer}: incomplete expert {expert}: {sorted(roles)}")
        by_layer[layer].append(
            (expert, [span for k in role_order for span in parts[k]])
        )
    spans = {}
    for layer, experts in by_layer.items():
        for _, triplet in experts:
            for start, size in triplet:
                if start in spans:
                    raise ArtifactError("duplicate expert range")
                spans[start] = (size, layer)
    todo = sorted(list(spans) + list(tables))
    if order is not None and set(order) != set(by_layer):
        raise ArtifactError("expert order must cover all routed layers")
    logical = physical = 0
    extents = []

    def linear(start, length):
        nonlocal physical
        extents.append(v4.Extent(start, physical, length))
        physical += length

    def preserve(start, length):
        nonlocal physical
        # A gap can include aligned objects between two banks.
        physical += (start - physical) % 256
        linear(start, length)

    for start in todo:
        if start < logical:
            raise ArtifactError("overlapping projections")
        if start > logical:
            preserve(logical, start - logical)
        if start in tables:
            size, rb = tables[start]
            physical = align_up(physical, 4096)
            x = v4.Extent(start, physical, size, 4096 // rb * rb, 4096)
            extents.append(x)
            physical += x.stored
        else:
            size, layer = spans[start]
            if layer in by_layer:
                experts = dict(by_layer.pop(layer))
                ids = sorted(experts) if order is None else order[layer]
                if (
                    not isinstance(ids, list)
                    or any(type(i) is not int for i in ids)
                    or sorted(ids) != sorted(experts)
                ):
                    raise ArtifactError(f"{layer}: invalid expert permutation")
                for expert in ids:
                    physical = align_up(physical, 4096)
                    for offset, length in experts[expert]:
                        physical = align_up(physical, 256)
                        linear(offset, length)
        logical = start + size
    end = objects[-1].offset + objects[-1].bytes
    if logical < end:
        preserve(logical, end - logical)
    return v4.Storage(sorted(extents, key=lambda x: x.logical))


def _digest(artifact, index, chunks):
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk)
        yield chunk
    if artifact.hashes:
        at = 64 + 32 * index
        if h.digest() != artifact.hashes[at : at + 32]:
            raise ArtifactError(f"{artifact.objects[index].id}: SHA-256 mismatch")


def verify(artifact):
    for i, obj in enumerate(artifact.objects):
        for _ in _digest(artifact, i, artifact.iter_object(obj.id)):
            pass


def repack(
    source,
    output,
    *,
    version=DEFAULT_VERSION,
    group=False,
    pages=False,
    profile=None,
    order=None,
    max_file_bytes=None,
    provenance_extra=None,
):
    with Artifact(source) as a:
        d = a.directory
        provenance = dict(d.provenance or {})
        if provenance_extra is not None:
            provenance["expert_pack"] = provenance_extra
        specs = [_spec(obj) for obj in a.objects]
        counts = a.profile
        if profile is not None:
            if (
                not isinstance(profile, dict)
                or profile.get("version") != 1
                or profile.get("artifact_id") != a.artifact_id.hex()
            ):
                raise ArtifactError("profile belongs to another artifact")
            counts = profile.get("counts")
            if (
                not isinstance(counts, list)
                or not counts
                or any(not isinstance(row, list) or not row for row in counts)
            ):
                raise ArtifactError("invalid expert profile")
            # Individually named banks expose their widths without a model loader.
            # Families with fused banks check their geometry when binding the model.
            widths = defaultdict(set)
            for name in d.bindings:
                match = re.fullmatch(r"text/layers/(\d+)/moe/experts/(\d+)/gate", name)
                if match:
                    widths[int(match[1])].add(int(match[2]))
            if widths and (
                len(counts) < len(widths)
                or any(
                    widths[layer] != set(range(len(counts[i])))
                    for i, layer in enumerate(sorted(widths))
                )
            ):
                raise ArtifactError("expert profile bank width differs from model")
        if version == 3 and counts:
            raise ArtifactError("v3 cannot preserve embedded expert profile")
        if order is not None:
            group = True
        storage = plan_storage(
            d, plan_objects(specs), group=group, pages=pages, order=order
        )
        with ArtifactWriter(
            output,
            specs,
            components=d.components,
            bindings=d.bindings,
            uses=d.uses,
            metadata=d.metadata,
            provenance=provenance,
            version=version,
            storage=storage,
            profile=counts,
            max_file_bytes=max_file_bytes,
        ) as writer:
            for i, obj in enumerate(a.objects):
                chunks = a.iter_object(obj.id)
                writer.write_object(
                    obj.id, _digest(a, i, chunks) if a.hashes else chunks
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("verify")
    check.add_argument("source")
    p = commands.add_parser("repack")
    p.add_argument("source")
    p.add_argument("output")
    add_artifact_version(p, "--version")
    p.add_argument("--group-experts", action="store_true")
    p.add_argument("--page-rows", action="store_true")
    p.add_argument("--profile", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--pack-provenance", type=Path,
                   help="JSON merged under provenance.expert_pack")
    p.add_argument("--max-file-bytes", type=int)
    args = parser.parse_args()
    if args.action == "verify":
        with Artifact(args.source) as a:
            verify(a)
            print(
                "Verified object SHA-256 digests"
                if a.hashes
                else "Read all v3 objects (no digests)"
            )
    else:
        repack(
            args.source,
            args.output,
            version=args.version,
            group=args.group_experts,
            pages=args.page_rows,
            profile=json.loads(args.profile.read_bytes()) if args.profile else None,
            order=json.loads(args.order.read_bytes()) if args.order else None,
            max_file_bytes=args.max_file_bytes,
            provenance_extra=(json.loads(args.pack_provenance.read_bytes())
                              if args.pack_provenance else None),
        )


if __name__ == "__main__":
    main()
