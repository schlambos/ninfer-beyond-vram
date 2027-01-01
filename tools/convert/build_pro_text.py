#!/usr/bin/env python3
"""Convert Agnes 3.1 Pro's text model into a NInfer artifact, streaming the hub's shards.

The routed experts are banked the way the engine's STQ reader and the Xing converter store them:
one object per layer, bank and width, holding that width's experts in expert order, with one
binding per expert naming its part of the object. The logical model therefore holds a handful of
parameters per layer instead of one per expert, which is what makes preparation fast.

Objects are written in layer order and the next layer's shards are fetched while this one encodes,
so a layer's working set stays resident and no shard is fetched twice.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"
Q8 = "q8_g32_fp16"


def width_format(width: float) -> str:
    rate = int(round(width * 16))
    return f"stq{rate / 16:g}_row_bf16".replace(".", "_")


def width_key(width: float) -> str:
    return str(int(round(width * 16)))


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


def bank_source(store, hf_name: str, shape, offsets: list[int], per_expert: int, k: int):
    """The rows of `offsets`' experts, in that order, read from one checkpoint tensor. Whole
    rows at a time: a row never crosses an expert, so a probe reads one row, not one element
    times the row width."""
    from tools.convert.sources.logical import LogicalSource

    def read(begin: int, end: int) -> torch.Tensor:
        first, last = begin // per_expert, (end - 1) // per_expert
        first_offset = offsets[first] + begin % per_expert
        last_end = offsets[last] + (end - 1) % per_expert + 1
        if first == last:
            return store.read_flat(hf_name, first_offset, last_end)
        whole = store.read_flat(hf_name, first_offset, last_end)
        # Cut the experts back out in their bank order.
        pieces, pos = [], 0
        for index in range(first, last + 1):
            start = 0 if index == first else offsets[index] - offsets[first]
            stop = (len(whole) if index == last
                    else offsets[index + 1] - offsets[first])
            pieces.append(whole[start:stop])
        return torch.cat(pieces)

    return LogicalSource(tuple(shape), f"{hf_name}:bank", read)


def bank_experts(model, store, layers, plan) -> dict:
    """Replace the per-expert gate/up and down parameters with one bank per layer and width."""
    from tools.convert.model import Parameter

    config = model.config
    h, w, count = config["hidden_size"], config["moe_intermediate_size"], config["num_experts"]
    banks: dict[tuple[int, str, str], dict] = {}
    removed = set()
    for local, stored in enumerate(layers):
        widths = plan["layers"][str(stored)]
        for bank, rows, k, hf in (("gate_up", 2 * w, h, "mlp.experts.gate_up_proj"),
                                  ("down", h, w, "mlp.experts.down_proj")):
            name_field = "gate_up_widths" if bank == "gate_up" else "down_widths"
            groups: dict[float, list[int]] = {}
            for expert, width in enumerate(widths[name_field]):
                groups.setdefault(float(width), []).append(expert)
            for expert in range(count):
                for role in ("gate", "up", "down"):
                    name = f"text/layers/{local}/moe/experts/{expert}/{role}"
                    if name in model.parameters:
                        del model.parameters[name]
                        removed.add(name)
            for width, experts in groups.items():
                per_expert = rows * k
                offsets = [expert * per_expert for expert in experts]
                name = f"text/layers/{local}/moe/bank/{bank}/w{width_key(width)}"
                model.add(Parameter(
                    name, (len(experts) * rows, k),
                    bank_source(store, f"model.language_model.layers.{stored}.{hf}",
                                (len(experts) * rows, k), offsets, per_expert, k),
                    None, (f"text/layers/{local}/ffn_input",), "bf16", residency="text"))
                banks[(local, bank, width_key(width))] = {
                    "parameter": name, "experts": experts, "rows": rows, "k": k}
    model.packing_groups[:] = [group for group in model.packing_groups if not set(group) & removed]
    return banks


def main(argv=None) -> int:
    args = parse_args(argv)
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ResourceSpec
    from tools.artifact.tensor_output import TensorOutput
    from tools.artifact.writer import ArtifactWriter
    from tools.convert import agnes_pro
    from tools.convert.methods import grouped_absmax
    from tools.convert.orbitquant import input_basis, stq_absmax
    from tools.convert.qwen4_exp_ngram import configure_ngram_artifact
    from tools.convert.recipe import Recipe
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource

    raw = json.loads((args.hf_root / "config.json").read_text())
    source = RemoteSafetensorsSource(args.hf_root, REPO, REVISION, args.rolling,
                                     workers=args.workers,
                                     max_cached_bytes=args.max_cached_bytes,
                                     config=agnes_pro.normalize_config(raw))
    source.raw_config = raw
    model = agnes_pro.build_model(source, components=("text",),
                                  layers=tuple(args.layers) if args.layers else None)
    if "ngram" in model.components:
        configure_ngram_artifact(model, Artifact(args.table))

    plan = json.loads(args.plan.read_text())
    alias_map = {int(k): int(v) for k, v in json.loads(args.alias_map.read_text()).items()}
    layers = model.source_layers or tuple(range(model.config["num_hidden_layers"]))
    banks = bank_experts(model, source, layers, plan)
    recipe = Recipe(model)

    basis_config = SimpleNamespace(rotation_seed=0, block_size="paper", rotation_rounds="auto",
                                   activation_quantizer="absmax_int8")
    bases: dict[int, dict] = {}

    def basis(width: int) -> dict:
        if width not in bases:
            bases[width] = input_basis(basis_config, width)
        return bases[width]

    # One measure per input width: the methods themselves quantize in blocks, so the STQ search
    # runs against the whole bank in one job rather than a job per expert matrix.
    from tools.convert.methods import import_encoded
    from tools.convert.orbitquant import _rotated

    import numpy as np
    from orbitquant.trellis import encode_stq

    for (local, bank, key), entry in banks.items():
        width = int(key) / 16
        recipe.assign(entry["parameter"], format=width_format(width), layout="auto",
                      method=stq_absmax)
        for input_name in model.parameters[entry["parameter"]].inputs:
            recipe.use(entry["parameter"], input_name, activation_policy="AllowA8",
                       auxiliaries=basis(entry["k"]))

    for name, parameter in model.parameters.items():
        if "/moe/bank/" in name:
            continue
        if name in ("text/token_embedding", "text/output_head"):
            recipe.assign(name, format=Q8, layout="auto", method=grouped_absmax)
            for input_name in parameter.inputs:
                recipe.use(name, input_name, activation_policy="AllowA8")
            continue
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        role = "/".join(name.split("/")[3:])
        trunk = (role.startswith(("attention/", "gdn/")) and not role.endswith(
            ("/a_projection", "/b_projection"))) or role.startswith("moe/shared/")
        if trunk:
            recipe.assign(name, format=Q8, layout="auto", method=grouped_absmax)
            for input_name in parameter.inputs:
                recipe.use(name, input_name, activation_policy="AllowA8")

    prepare_started = time.perf_counter()
    prepared = recipe.prepare(device=args.device, rows_per_chunk=args.rows_per_chunk)
    print(f"prepared {len(prepared.weights)} objects from {len(model.parameters)} parameters "
          f"in {time.perf_counter() - prepare_started:.1f}s", flush=True)

    # One binding per expert, naming its part of its bank's object, and the Uses of expert 0,
    # which the engine reads for every expert's input bases.
    object_of = {job.parameters[0]: job.spec.id for job in prepared.weights}
    bindings = dict(prepared.bindings)
    uses = [dict(use) for use in prepared.uses]
    use_of = {use["parameter"]: use for use in uses}
    for (local, bank, key), entry in banks.items():
        oid = object_of[entry["parameter"]]
        per_expert = entry["rows"] * entry["k"]
        for index, expert in enumerate(entry["experts"]):
            bindings[f"text/layers/{local}/moe/experts/{expert}/{bank}"] = {
                "parts": [{"object": oid,
                           "range": [index * per_expert, (index + 1) * per_expert]}]}
        first = f"text/layers/{local}/moe/experts/0/{bank}"
        if first not in bindings:
            index = entry["experts"].index(0)
            bindings[first] = {"parts": [{"object": oid,
                                          "range": [index * per_expert, (index + 1) * per_expert]}]}
        use = dict(use_of[entry["parameter"]])
        use["parameter"] = first
        if bank == "down":
            use["input"] = f"text/layers/{local}/moe/experts/0/product"
        uses.append(use)

    def layer_of(job) -> int:
        name = job.parameters[0]
        return int(name.split("/")[2]) if name.startswith("text/layers/") else -1

    jobs = sorted(prepared.weights, key=lambda job: (layer_of(job), job.parameters[0]))
    specs = ([ResourceSpec(key, len(value)) for key, value in model.resources.items()]
             + [job.spec for job in jobs]
             + [spec for spec, _ in prepared.auxiliaries])
    stored_of = dict(enumerate(layers))

    def layer_files(local: int) -> set[str]:
        if local < 0:
            return set()
        prefix = f"model.language_model.layers.{stored_of[local]}."
        return {source.weight_map[name].name for name in source.weight_map
                if name.startswith(prefix)}

    def prefetch(local: int) -> None:
        for filename in layer_files(local):
            try:
                source.ensure(filename)
            except Exception as error:
                print(f"  [prefetch] {filename}: {error}", flush=True)

    started = time.perf_counter()
    report = {"components": model.components, "output": str(args.out),
              "provenance": {"repo": REPO, "revision": REVISION, "plan": str(args.plan),
                             "table": str(args.table)},
              "objects": len(specs), "parameters": len(model.parameters)}
    with ArtifactWriter(args.out, specs, components=model.components, bindings=bindings,
                        uses=uses, metadata={"name": "Agnes-3.1-Pro-text"},
                        provenance=report["provenance"]) as writer:
        for object_id, data in model.resources.items():
            writer.write_object(object_id, data)
        current, pending, written, layer_started = None, None, 0, started
        for job in jobs:
            local = layer_of(job)
            if local != current:
                if pending is not None:
                    pending.join()
                if current is not None:
                    elapsed = time.perf_counter() - layer_started
                    print(f"  [layer {current}] {written} objects, {elapsed:.0f}s, "
                          f"{source.bytes_downloaded / 2 ** 30:.1f} GiB fetched", flush=True)
                pending = threading.Thread(target=prefetch, args=(local + 1,), daemon=True)
                pending.start()
                current, layer_started = local, time.perf_counter()
            target = TensorOutput(writer, job.spec.id)
            job.prepared.produce(target)
            written += 1
        for spec, data in prepared.auxiliaries:
            writer.write_object(spec.id, data)
        report["payload_bytes"] = writer.directory.payload_bytes
        report["artifact_id"] = writer.artifact_id.hex()
    report["seconds"] = time.perf_counter() - started
    Path(str(args.out) + ".conversion.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("output", "objects", "payload_bytes", "seconds")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
