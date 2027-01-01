#!/usr/bin/env python3
"""Stream Agnes 3.1 Pro into a banked NInfer artifact, using the Xing converter's write path.

This deliberately does not use Recipe.prepare(): the logical model is planned directly into
objects, so preparation is metadata work rather than tens of thousands of source probes. Routed
experts are one object per layer/bank/width, in expert order, with per-expert part bindings. STQ
encoding, RPBH rotation, Q8 trunk encoding and the artifact writer are ported from the existing
Xing/NInfer paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"
Q8 = "q8_g32_fp16"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--rolling", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--alias-map", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows-per-chunk", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-cached-bytes", type=int, default=12 << 30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", type=int, nargs=2, default=None)
    return parser.parse_args(argv)


def hf_name_of(label: str) -> str:
    match = re.search(r"(model\.language_model\.[A-Za-z0-9_.]+|lm_head\.weight)", label)
    if match is None:
        raise ValueError(f"cannot find checkpoint tensor in source label {label!r}")
    return match.group(1)


def main(argv=None) -> int:
    args = parse_args(argv)
    from tools.artifact.layouts import trellis_tiles_geometry
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ResourceSpec, TensorSpec, plan_objects
    from tools.artifact.tensor_output import TensorOutput
    from tools.artifact.writer import ArtifactWriter
    from tools.convert import agnes_pro
    from tools.convert.build_pro_text import bank_experts, width_format, width_key
    from tools.convert.methods import _DIRECT_DTYPES
    from tools.convert.orbitquant import input_basis
    from tools.convert.qwen4_exp_ngram import configure_ngram_artifact
    from tools.convert.quantization.groupwise import quantize_matrix
    from tools.convert.recipe import default_layout
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource
    from tools.convert.xing4_1_flash import HadamardCache, encode_stq_expert

    started_all = time.perf_counter()
    raw = json.loads((args.hf_root / "config.json").read_text())
    # Production reads always come from the rolling shard. Only sub-64-KiB direct vectors may use
    # a range read; no expert matrix chunk can become an HTTP request.
    source = RemoteSafetensorsSource(
        args.hf_root, REPO, REVISION, args.rolling, workers=args.workers,
        max_cached_bytes=args.max_cached_bytes, config=agnes_pro.normalize_config(raw),
        small_read_bytes=64 << 10)
    source.raw_config = raw
    model = agnes_pro.build_model(source, components=("text",),
                                  layers=tuple(args.layers) if args.layers else None)
    if "ngram" in model.components:
        configure_ngram_artifact(model, Artifact(args.table))

    plan = json.loads(args.plan.read_text())
    alias_map = json.loads(args.alias_map.read_text())
    if alias_map:
        raise ValueError("this interim stores every visit expanded; aliasing is out of scope")
    layers = model.source_layers or tuple(range(model.config["num_hidden_layers"]))
    banks = bank_experts(model, source, layers, plan)

    basis_config = SimpleNamespace(rotation_seed=0, block_size="paper", rotation_rounds="auto",
                                   activation_quantizer="absmax_int8")
    bases: dict[int, dict] = {}

    def basis(width: int) -> dict:
        if width not in bases:
            bases[width] = input_basis(basis_config, width)
        return bases[width]

    # Build the complete object plan before opening the writer: object sizes must be known before
    # placement. No source values are read here.
    jobs: list[dict] = []
    for name, parameter in model.parameters.items():
        if "/moe/bank/" in name:
            continue
        local = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        role = "/".join(name.split("/")[3:]) if local >= 0 else name
        quantized = name in ("text/token_embedding", "text/output_head")
        if local >= 0 and parameter.projection:
            quantized = ((role.startswith(("attention/", "gdn/")) and not role.endswith(
                ("/a_projection", "/b_projection"))) or role.startswith("moe/shared/"))
        fmt = Q8 if quantized else parameter.direct_format
        hf_name = hf_name_of(parameter.source.label)
        jobs.append({"kind": "tensor", "name": name, "parameter": parameter, "fmt": fmt,
                     "local": local, "group": local, "hf_name": hf_name,
                     "file": source.weight_map[hf_name].name})
    for (local, bank, key), entry in banks.items():
        stored = layers[local]
        hf = ("mlp.experts.gate_up_proj" if bank == "gate_up" else "mlp.experts.down_proj")
        hf_name = f"model.language_model.layers.{stored}.{hf}"
        jobs.append({"kind": "stq", "name": entry["parameter"], "local": local,
                     "group": local, "bank": bank, "key": key, "entry": entry,
                     "fmt": width_format(int(key) / 16), "hf_name": hf_name,
                     "file": source.weight_map[hf_name].name})

    # Fetch only files that actually hold a planned tensor. The checkpoint also stores the PLE
    # hash buffers and 128 n-gram shards beside layer 1; neither belongs to the text artifact.
    layer_files = {local: set() for local in range(len(layers))}
    for job in jobs:
        if job["local"] >= 0:
            layer_files[job["local"]].add(job["file"])
    # Global tensors are written with the first layer that shares their shard, avoiding a second
    # pass over that shard later.
    for job in jobs:
        if job["group"] >= 0:
            continue
        sharing = [local for local, files in layer_files.items() if job["file"] in files]
        job["group"] = min(sharing) if sharing else -1
    jobs.sort(key=lambda job: (job["group"], 0 if job["kind"] == "tensor" else 1,
                               job["file"], job["name"]))

    aux_specs = []
    aux_data = []
    aux_ids: dict[tuple[int, str], str] = {}
    for width in sorted({entry["k"] for entry in banks.values()}):
        for role, value in basis(width).items():
            oid = f"auxiliary/{len(aux_specs):06d}"
            aux_ids[(width, role)] = oid
            aux_specs.append(TensorSpec(oid, value.shape, value.format, "contiguous_le_v1"))
            aux_data.append((oid, value.data))

    specs = [ResourceSpec(key, len(value)) for key, value in model.resources.items()] + aux_specs
    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    for index, job in enumerate(jobs):
        oid = f"weight/{index:06d}"
        job["oid"] = oid
        if job["kind"] == "stq":
            entry = job["entry"]
            shape = (len(entry["experts"]) * entry["rows"], entry["k"])
            spec = TensorSpec(oid, shape, job["fmt"], "trellis_tiles_m16_v1")
            job["spec"] = spec
            per_expert = entry["rows"] * entry["k"]
            for position, expert in enumerate(entry["experts"]):
                bindings[f"text/layers/{job['local']}/moe/experts/{expert}/{job['bank']}"] = {
                    "parts": [{"object": oid,
                               "range": [position * per_expert, (position + 1) * per_expert]}]}
            continue
        parameter = job["parameter"]
        spec = TensorSpec(oid, parameter.shape, job["fmt"], default_layout(job["fmt"]))
        job["spec"] = spec
        bindings[job["name"]] = {"object": oid}
    specs.extend(job["spec"] for job in jobs)

    for job in jobs:
        if job["kind"] == "tensor":
            parameter = job["parameter"]
            for input_name in parameter.inputs:
                uses.append({"parameter": job["name"], "input": input_name,
                             "activation_policy": "AllowA8" if job["fmt"] == Q8 else "A16Only"})
        else:
            local, bank, entry = job["local"], job["bank"], job["entry"]
            expert0 = f"text/layers/{local}/moe/experts/0/{bank}"
            input_name = (f"text/layers/{local}/ffn_input" if bank == "gate_up"
                          else f"text/layers/{local}/moe/experts/0/product")
            uses.append({"parameter": expert0, "input": input_name,
                         "activation_policy": "AllowA8",
                         "auxiliaries": {role: {"object": aux_ids[(entry["k"], role)]}
                                         for role in ("rpbh_permutation", "rpbh_signs")}})

    prepare_seconds = time.perf_counter() - started_all
    planned = plan_objects(specs)
    logical_bytes = planned[-1].offset + planned[-1].bytes
    print(f"planned {len(jobs)} weight objects from {len(model.parameters)} logical parameters; "
          f"prepare={prepare_seconds:.2f}s logical={logical_bytes / 2 ** 30:.3f} GiB", flush=True)

    provenance = {
        "source_repo": REPO, "source_revision": REVISION,
        "precision_plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "conversion_method": "xing_style_streamed_banked_stq_v1",
        "ngram_table": str(args.table),
        "ngram_table_sha256": model.components.get("ngram", {}).get("config", {}).get("table_sha256"),
        "aliasing": "none; all visits stored expanded",
    }
    metadata = {"name": "Agnes-3.1-Pro-Interim-UniformSTQ2_5"}
    had_cache = HadamardCache(torch.device(args.device))
    write_started = time.perf_counter()
    layer_stats = []

    def prefetch(local: int) -> None:
        if local not in layer_files:
            return
        for filename in sorted(layer_files[local]):
            try:
                source.ensure(filename)
            except Exception as error:
                print(f"  [prefetch] {filename}: {error}", flush=True)

    with ArtifactWriter(args.out, specs, components=model.components, bindings=bindings,
                        uses=uses, metadata=metadata, provenance=provenance, version=4) as writer:
        for object_id, data in model.resources.items():
            writer.write_object(object_id, data)
        for object_id, data in aux_data:
            writer.write_object(object_id, data)

        current = None
        pending = None
        layer_started = write_started
        layer_bytes = 0
        layer_objects = 0
        layer_download_start = 0
        for job in jobs:
            local = job["group"]
            if local != current:
                if pending is not None:
                    pending.join()
                if current is not None:
                    elapsed = time.perf_counter() - layer_started
                    downloaded = sum(source.downloaded_by_file.get(f, 0)
                                     for f in layer_files.get(current, ()))
                    rate = layer_bytes / max(elapsed, 1e-9) / 1e6
                    ratio = downloaded / max(layer_bytes, 1)
                    stat = {"layer": current, "seconds": elapsed, "bytes": layer_bytes,
                            "write_MB_s": rate, "downloaded_bytes": downloaded,
                            "input_output_ratio": ratio, "objects": layer_objects}
                    layer_stats.append(stat)
                    print(f"  [layer {current}] objects={layer_objects} bytes={layer_bytes} "
                          f"seconds={elapsed:.1f} write={rate:.1f} MB/s "
                          f"input:output={ratio:.2f}:1 fetched={downloaded / 2 ** 30:.2f} GiB",
                          flush=True)
                    # Files needed by the next layer stay cached; all others are reclaimed.
                    for filename in set(layer_files.get(current, ())) - set(layer_files.get(local, ())):
                        source.release(filename)
                pending = threading.Thread(target=prefetch, args=(local + 1,), daemon=True)
                pending.start()
                current = local
                layer_started = time.perf_counter()
                layer_bytes = 0
                layer_objects = 0
                layer_download_start = source.bytes_downloaded

            oid = job["oid"]
            if job["kind"] == "tensor":
                parameter = job["parameter"]
                output = TensorOutput(writer, oid)
                if job["fmt"] == Q8:
                    rows, k = parameter.shape
                    for begin in range(0, rows, args.rows_per_chunk):
                        end = min(rows, begin + args.rows_per_chunk)
                        values = parameter.source.values(begin * k, end * k).reshape(end - begin, k)
                        encoded = quantize_matrix(values, Q8, device=args.device)
                        output.write_codes(begin, encoded.codes, encoded.scales)
                else:
                    total = math.prod(parameter.shape)
                    width = parameter.shape[-1] if len(parameter.shape) > 1 else 1
                    step = max(1, args.rows_per_chunk * width)
                    dtype = _DIRECT_DTYPES[job["fmt"]]
                    for begin in range(0, total, step):
                        end = min(total, begin + step)
                        values = parameter.source.values(begin, end).to(dtype=dtype)
                        output.write_values(begin, values)
            else:
                entry = job["entry"]
                rows, k = entry["rows"], entry["k"]
                per_expert = rows * k
                geometry = trellis_tiles_geometry(job["fmt"], job["spec"].shape)
                code_cursor = 0
                norm_buf = bytearray()
                bits = int(job["key"]) / 16
                # Encode several experts in one trellis call. The object already stores these
                # experts consecutively, so batching changes kernel launch overhead, not the
                # artifact's row order or binding layout.
                batch_experts = 8
                for first in range(0, len(entry["experts"]), batch_experts):
                    batch = entry["experts"][first:first + batch_experts]
                    matrices = [source.read_flat(job["hf_name"], expert * per_expert,
                                                 (expert + 1) * per_expert).reshape(rows, k)
                                for expert in batch]
                    matrix = matrices[0] if len(matrices) == 1 else torch.cat(matrices, dim=0)
                    del matrices
                    tile_bytes, norm_bytes, _, _ = encode_stq_expert(matrix, bits, had_cache)
                    del matrix
                    writer.write_region(oid, code_cursor, tile_bytes)
                    code_cursor += len(tile_bytes)
                    norm_buf.extend(norm_bytes)
                if code_cursor != geometry.code_plane_bytes:
                    raise RuntimeError(f"{oid}: STQ code plane {code_cursor} != "
                                       f"{geometry.code_plane_bytes}")
                if geometry.scale_plane_offset > geometry.code_plane_bytes:
                    writer.write_zeros(oid, geometry.code_plane_bytes,
                                       geometry.scale_plane_offset - geometry.code_plane_bytes)
                writer.write_region(oid, geometry.scale_plane_offset, norm_buf)
                if len(norm_buf) != geometry.scale_plane_bytes:
                    raise RuntimeError(f"{oid}: STQ norm plane {len(norm_buf)} != "
                                       f"{geometry.scale_plane_bytes}")
                del norm_buf
                torch.cuda.empty_cache()
            layer_bytes += writer.by_id[oid].bytes
            layer_objects += 1

        if pending is not None:
            pending.join()
        if current is not None:
            elapsed = time.perf_counter() - layer_started
            downloaded = sum(source.downloaded_by_file.get(f, 0)
                             for f in layer_files.get(current, ()))
            stat = {"layer": current, "seconds": elapsed, "bytes": layer_bytes,
                    "write_MB_s": layer_bytes / max(elapsed, 1e-9) / 1e6,
                    "downloaded_bytes": downloaded,
                    "input_output_ratio": downloaded / max(layer_bytes, 1),
                    "objects": layer_objects}
            layer_stats.append(stat)
            print(f"  [layer {current}] objects={layer_objects} bytes={layer_bytes} "
                  f"seconds={elapsed:.1f} write={stat['write_MB_s']:.1f} MB/s "
                  f"input:output={stat['input_output_ratio']:.2f}:1 "
                  f"fetched={downloaded / 2 ** 30:.2f} GiB", flush=True)
        artifact_id = writer.artifact_id.hex()
        payload_bytes = writer.directory.payload_bytes

    file_hash = hashlib.sha256()
    fd = os.open(args.out, os.O_RDONLY)
    try:
        offset = 0
        while True:
            block = os.pread(fd, 16 * 1024 * 1024, offset)
            if not block:
                break
            file_hash.update(block)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, offset, len(block), os.POSIX_FADV_DONTNEED)
            offset += len(block)
    finally:
        os.close(fd)
    source.close()
    report = {
        "output": str(args.out), "file_bytes": args.out.stat().st_size,
        "file_sha256": file_hash.hexdigest(), "artifact_id": artifact_id,
        "payload_bytes": payload_bytes, "prepare_seconds": prepare_seconds,
        "write_seconds": time.perf_counter() - write_started,
        "total_seconds": time.perf_counter() - started_all,
        "total_bytes_downloaded": source.bytes_downloaded,
        "objects": len(jobs), "logical_parameters": len(model.parameters),
        "banked_expert_objects": len(banks), "layer_stats": layer_stats,
        "provenance": provenance,
    }
    Path(str(args.out) + ".conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("output", "file_bytes", "file_sha256", "artifact_id",
                                               "prepare_seconds", "write_seconds",
                                               "total_bytes_downloaded")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
