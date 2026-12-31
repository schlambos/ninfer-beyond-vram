"""Agnes 3.1 Flash in OrbitQuant STQ, converted from the official BF16 weights.

    python -m tools.convert --model models/agnes31/src \\
        --model-remote Agnes-AI/Agnes-3.1-Flash@1dee682a8f3fd044fe6fc58c4306cb39124db1e5 \\
        --recipe scripts/agnes31/agnes31_stq.py:agnes31_stq \\
        --components text,mtp --source ngram=<table>.ninfer --device cuda --out <artifact>.ninfer

Agnes 3.1 Flash is Qwen4-35B-A3B mathematics at 48 layers, of which layers 20-27 repeat layers
16-19 bit for bit. The recipe therefore

* stores the trunk and the routed experts as OrbitQuant STQ tiles in an RPBH-rotated basis,
  with the bit width of each routed-expert bank taken from the sensitivity allocation
  (`--allocation FILE`, or the uniform default);
* gives every expert one `gate_up` object (its gate rows, then its up rows) and one `down`
  object, which is the layout src/models/qwen4_exp/model.cpp::bind_stq_experts reads, and
  puts the RPBH tables of the layer's inputs in the Uses of expert 0 only;
* aliases layers 20-27 to layers 16-19, so the three visits to the middle four layers share one
  stored copy while each visit keeps its own recurrent, convolution, KV and indexer state;
* keeps the router, the GDN controls, the norms and the small hyper-connection inject matrices in
  their direct representation, stores the hyper-connection mixers as GGUF Q8_0 rows (HC8) and the
  token table as FP8 rows;
* names the rows of an already converted n-gram table artifact instead of reading them.
"""
from __future__ import annotations

import json
import os
from functools import cache
from math import prod
from pathlib import Path

import torch

from dataclasses import replace

from tools.convert.methods import grouped_absmax, import_encoded
from tools.convert.model import Parameter
from tools.convert.official_recipes import _hyper_connection_matrix, _q8_0_source
from tools.convert.orbitquant import input_basis, stq_absmax
from tools.convert.qwen4_exp_ngram import configure_ngram
from tools.convert.sources.logical import LogicalSource

# The three visits to the middle four layers, by source layer.
SHARED = {20: 16, 21: 17, 22: 18, 23: 19, 24: 16, 25: 17, 26: 18, 27: 19}

# The widths of the routed experts and the trunk's projections when the allocation names none.
DEFAULT_EXPERT_BITS = 3.0
DEFAULT_TRUNK_BITS = 6.0
DEFAULT_HEAD_BITS = 6.0

# Roles the recipe leaves in their direct representation: the router decides which experts a
# token reads, the GDN a/b projections are the decay and beta controls, and the shared-expert
# score is a single row, which STQ's 16-row tiles cannot hold.
DIRECT_ROLES = ("/moe/router", "/moe/shared_score", "/gdn/a_projection", "/gdn/b_projection")

TRUNK_ROLES = (
    "/attention/query", "/attention/gate", "/attention/key", "/attention/value",
    "/attention/output", "/indexer/query", "/indexer/key",
    "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
    "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
    "/ple/key", "/ple/value",
)


def grouped_absmax_cpu(request):
    """tools/convert/methods.py::grouped_absmax on the host, for a matrix that does not fit
    beside the STQ workspace on the device."""
    return grouped_absmax(replace(request, device="cpu"))


def stq_format(bits: float) -> str:
    return f"stq{bits:g}_row_bf16".replace(".", "_")


def orbit_config():
    """The OrbitQuant settings the STQ tiles and their input bases are computed with: RPBH
    rotation, STQ weights and INT8 absmax activations, which need no activation codebook."""
    from orbitquant import OrbitQuantConfig

    return OrbitQuantConfig(activation_quantizer="absmax_int8", activation_bits=8)


def load_allocation() -> dict[str, float]:
    path = os.environ.get("AGNES31_ALLOCATION")
    if not path:
        return {}
    data = json.loads(Path(path).read_text())
    return {str(name): float(bits) for name, bits in data.items()}


def stacked(gate: LogicalSource, up: LogicalSource, shape, label: str) -> LogicalSource:
    """The gate rows and then the up rows of one expert as a single logical matrix."""
    half = prod(gate.shape)

    def read(begin: int, end: int) -> torch.Tensor:
        parts = []
        low, high = max(begin, 0), min(end, half)
        if low < high:
            parts.append(gate.values(low, high))
        low, high = max(begin, half), min(end, 2 * half)
        if low < high:
            parts.append(up.values(low - half, high - half))
        if not parts:
            return gate.values(0, 0)
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    return LogicalSource(tuple(shape), label, read)


def merge_experts(model, recipe, prefix: str, count: int) -> None:
    """One `gate_up` object an expert. Every expert keeps the Use of the original gate, because
    tools/convert/orbitquant.py::stq_absmax reads the input basis from the Uses of the matrix it
    encodes; the engine reads the bases of a layer's inputs from the Uses of expert 0."""
    for expert in range(count):
        gate, up = f"{prefix}{expert}/gate", f"{prefix}{expert}/up"
        name = f"{prefix}{expert}/gate_up"
        source_gate, source_up = model.parameters[gate], model.parameters[up]
        shape = (2 * source_gate.shape[0], source_gate.shape[1])
        source = stacked(source_gate.source, source_up.source, shape, name)
        recipe.remove([gate, up])
        model.add(Parameter(name, shape, source, inputs=source_gate.inputs,
                            residency=source_gate.residency))
        recipe.add_parameter(name)


def agnes31_stq(model, recipe, sources):
    allocation = load_allocation()
    config = orbit_config()
    basis = cache(lambda width: input_basis(config, width))
    text = model.components["text"]["config"]
    layers = text["num_hidden_layers"]
    experts = text["num_experts"]

    def bits_for(name: str, default: float) -> float:
        return allocation.get(name, default)

    def stq(name: str, bits: float) -> None:
        parameter = model.parameters[name]
        if len(parameter.shape) != 2 or parameter.shape[0] % 16 or parameter.shape[1] % 16:
            raise ValueError(f"{name}: STQ tiles need whole 16 x 16 blocks, got {parameter.shape}")
        recipe.assign(name, format=stq_format(bits), method=stq_absmax,
                      activation_policy="AllowA8")
        for use in parameter.inputs:
            recipe.use(name, use, auxiliaries=basis(parameter.shape[1]))

    # The routed experts, one gate_up and one down object each.
    for layer in range(layers):
        merge_experts(model, recipe, f"text/layers/{layer}/moe/experts/", experts)
    if "mtp" in model.components:
        merge_experts(model, recipe, "mtp/layer/moe/experts/", experts)

    for name in list(model.parameters):
        parameter = model.parameters[name]
        if not name.startswith(("text/", "mtp/")):
            continue
        if name == "text/token_embedding":
            # The engine's FP8 token table is Qwen3.5's 248320 x 5120; a 2048-wide table takes
            # the native Q8 rows, which the embedding op reads a row of. Its 1 GiB of BF16 does
            # not fit beside the STQ workspace on a 6 GiB card, so it quantizes on the host.
            recipe.assign(name, format="q8_g32_fp16", method=grouped_absmax_cpu)
            continue
        if _hyper_connection_matrix(name, parameter):
            recipe.assign(name, format="gguf_q8_0", method=import_encoded,
                          source=_q8_0_source(parameter))
            continue
        if any(name.endswith(role) for role in DIRECT_ROLES):
            continue
        if "/moe/experts/" in name:
            # A per-expert width from the allocation wins over its layer bank's, which wins
            # over the default.
            role = "gate_up" if name.endswith("/gate_up") else "down"
            layer = name.split("/moe/experts/")[0]
            stq(name, bits_for(name, bits_for(f"{layer}/moe/experts/{role}",
                                              DEFAULT_EXPERT_BITS)))
            continue
        if name == "text/output_head":
            stq(name, bits_for(name, DEFAULT_HEAD_BITS))
            continue
        if any(name.endswith(role) for role in TRUNK_ROLES) or name in (
            "mtp/fc_embedding", "mtp/fc_hidden"
        ):
            stq(name, bits_for(name, DEFAULT_TRUNK_BITS))
            continue

    # The GDN controls are objects of their own, as the official recipes keep them.
    for name in list(model.parameters):
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)

    # The stored artifact holds each distinct layer once; the engine's plain loop visits run
    # stored layers 16-19 three times, so there is nothing to share here. A 48-layer artifact
    # built without stored layers aliases layers 20-27 to layers 16-19 instead.
    if layers == 48:
        for layer, target in SHARED.items():
            prefix, target_prefix = f"text/layers/{layer}/", f"text/layers/{target}/"
            for name in [n for n in model.parameters if n.startswith(prefix)]:
                recipe.share(name, target_prefix + name[len(prefix):])

    if "ngram" in model.components:
        configure_ngram(model, recipe, sources["ngram"])
