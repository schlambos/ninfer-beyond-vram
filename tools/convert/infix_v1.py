# Portions of this converter's model layout and math are adapted from the InfiX-V1-preview
# reference release (InfiX-ai/InfiX-V1-preview, revision f6914710a20bd8da433d60efad49eff5e97efff1),
# Copyright (c) 2026 InfiX, MIT License; see src/models/infix_v1/LICENSE-InfiX-V1 and NOTICE.
"""InfiX-V1 (InfixV1ForCausalLM) from its Hugging Face checkpoint.

InfiX-V1-preview stores its routed experts in MXFP4 (block 32, E2M1 codes with an E8M0 scale,
adjacent pairs packed low nibble first) and every other matrix in BF16, the vectors in F32. This
recipe keeps the stored formats: routed experts become ``gguf_mxfp4`` rows (the ggml block layout,
the nibble pairs reordered to lanes j and j + 16) in the family's banks, the BF16 matrices stay
BF16 words and the F32 and BF16 vectors are stored as F32. No value is re-quantised.

    python -m tools.convert --model HF_DIR --recipe infix_v1 --out model.ninfer

``HF_DIR`` is a directory with the release's ``config.json``, tokenizer files, generation
configuration and safetensors index (or the shards that the index names). Routed experts are the
model's 288 experts of width 1408, histograms in the bank order this engine reads:
``text/layers/N/moe/gate_up`` holds expert 0's gate rows then its up rows, then expert 1's, ...,
and ``text/layers/N/moe/down`` holds expert 0's down rows, then expert 1's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .gguf_blocks import dequantize_mxfp4
from .methods import cast_direct, import_encoded
from .model import Model, Parameter
from .resources import token_domain
from .sources.logical import EncodedRows, LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURES = ("InfixV1ForCausalLM",)
RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)


def pack_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pair lanes j and j+16 in ggml order. The checkpoint pairs adjacent lanes, low nibble first.

    Adapted from tools/convert/mistral5.py's pack_mxfp4 (same adjacent-pair checkpoint layout).
    """
    if (codes.dtype != np.uint8 or scales.dtype != np.uint8 or codes.ndim != 2 or
            codes.shape[1] % 16 or scales.shape != (len(codes), codes.shape[1] // 16)):
        raise ValueError("MXFP4 requires one exponent per 16 packed bytes in each row")
    if np.any(scales == 255):
        raise ValueError("MXFP4 contains a reserved E8M0 exponent")
    src = codes.reshape(*scales.shape, 16)
    blocks = np.empty((*scales.shape, 17), dtype=np.uint8)
    blocks[..., 0] = scales
    first, last = src[..., :8], src[..., 8:]
    blocks[..., 1::2] = (first & 15) | (last << 4)
    blocks[..., 2::2] = (first >> 4) | (last & 240)
    return blocks.reshape(len(codes), -1)


def _int(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"InfiX config: {name} must be an integer >= {minimum}")
    return value


def _number(value, name, *, minimum=0.0):
    if type(value) not in (int, float) or not np.isfinite(value) or value < minimum:
        raise ValueError(f"InfiX config: {name} must be a finite number >= {minimum}")
    return float(value)


def text_config(source: dict) -> dict:
    if source.get("architectures") != list(ARCHITECTURES) or source.get("model_type") != "infix_v1":
        raise ValueError(f"unsupported InfiX architecture {source.get('architectures')!r}")
    if source.get("tie_word_embeddings") is not False:
        raise ValueError("InfiX's output head is untied from its token table")
    if source.get("scoring_func") != "sigmoid" or source.get("norm_topk_prob") is not True:
        raise ValueError("InfiX routes by sigmoid scores renormalized over the chosen experts")
    if source.get("softmax_type") != "learnable":
        raise ValueError("InfiX attention has a learned sink per head")
    if source.get("qk_layernorm") is not True:
        raise ValueError("InfiX attention normalizes Q and K per head")
    if source.get("use_moe_router_bias") is not True or source.get("need_fp32_gate") is not True:
        raise ValueError("InfiX's router has an FP32 bias and an FP32 gate")
    if source.get("first_k_dense_replace") != 1:
        raise ValueError("InfiX layer 0 is its only dense block")
    if not source.get("rope_fp32", True) or not source.get("moe_router_weight_fp32", True):
        raise ValueError("InfiX's RoPE and router weight are FP32")
    layers = source.get("layer_types")
    n = _int(source.get("num_hidden_layers"), "num_hidden_layers")
    if not isinstance(layers, list) or len(layers) != n or any(
            kind not in ("full_attention", "sliding_attention") for kind in layers):
        raise ValueError("InfiX layer_types must name every block")
    limits = source.get("swiglu_limits")
    shared_limits = source.get("swiglu_limits_shared")
    if not isinstance(limits, list) or len(limits) != n or not isinstance(shared_limits, list) \
            or len(shared_limits) != n:
        raise ValueError("InfiX swiglu_limits must name every block")
    limit = _number(limits[0], "swiglu_limits[0]")
    shared_limit = _number(shared_limits[0], "swiglu_limits_shared[0]")
    if any(float(v) != limit for v in limits) or any(float(v) != shared_limit
                                                     for v in shared_limits):
        raise ValueError("InfiX swiglu limits must be uniform across blocks")
    out = {
        "architectures": list(ARCHITECTURES),
        "model_type": "infix_v1",
        "hidden_size": _int(source.get("hidden_size"), "hidden_size"),
        "vocab_size": _int(source.get("vocab_size"), "vocab_size"),
        "num_hidden_layers": n,
        "max_position_embeddings": _int(source.get("max_position_embeddings"),
                                        "max_position_embeddings"),
        "rms_norm_eps": _number(source.get("rms_norm_eps"), "rms_norm_eps", minimum=0.0),
        "num_attention_heads": _int(source.get("num_attention_heads"), "num_attention_heads"),
        "num_key_value_heads": _int(source.get("num_key_value_heads"), "num_key_value_heads"),
        "head_dim": _int(source.get("head_dim"), "head_dim"),
        "v_head_dim": _int(source.get("v_head_dim", source.get("head_dim")), "v_head_dim"),
        "rope_theta": _number(source.get("rope_theta"), "rope_theta"),
        "partial_rotary_factor": _number(source.get("partial_rotary_factor", 1.0),
                                         "partial_rotary_factor"),
        "swa_num_attention_heads": _int(source.get("swa_num_attention_heads",
                                                   source.get("num_attention_heads")),
                                        "swa_num_attention_heads"),
        "swa_num_key_value_heads": _int(source.get("swa_num_key_value_heads",
                                                   source.get("num_key_value_heads")),
                                        "swa_num_key_value_heads"),
        "swa_head_dim": _int(source.get("swa_head_dim", source.get("head_dim")), "swa_head_dim"),
        "swa_v_head_dim": _int(source.get("swa_v_head_dim", source.get("v_head_dim",
                                                                       source.get("head_dim"))),
                               "swa_v_head_dim"),
        "swa_rope_theta": _number(source.get("swa_rope_theta", source.get("rope_theta")),
                                  "swa_rope_theta"),
        "swa_partial_rotary_factor": _number(source.get("swa_partial_rotary_factor",
                                                        source.get("partial_rotary_factor", 1.0)),
                                             "swa_partial_rotary_factor"),
        "rotary_dim": int(source.get("head_dim") * float(source.get("partial_rotary_factor", 1.0))),
        "swa_rotary_dim": int(source.get("swa_head_dim", source.get("head_dim")) *
                              float(source.get("swa_partial_rotary_factor",
                                               source.get("partial_rotary_factor", 1.0)))),
        "sliding_window": _int(source.get("sliding_window"), "sliding_window"),
        "layer_types": list(layers),
        "dense_layers": 1,
        "intermediate_size": _int(source.get("intermediate_size"), "intermediate_size"),
        "num_experts": _int(source.get("n_routed_experts"), "n_routed_experts"),
        "num_experts_per_tok": _int(source.get("num_experts_per_tok"), "num_experts_per_tok"),
        "moe_intermediate_size": _int(source.get("moe_intermediate_size"), "moe_intermediate_size"),
        "shared_expert_intermediate_size": _int(source.get("shared_expert_intermediate_size"),
                                                "shared_expert_intermediate_size"),
        "routed_scaling_factor": _number(source.get("routed_scaling_factor", 1.0),
                                         "routed_scaling_factor"),
        "use_moe_router_bias": True,
        "need_fp32_gate": True,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "softmax_type": "learnable",
        "swiglu_limit": limit,
        "swiglu_limit_shared": shared_limit,
        "tie_word_embeddings": False,
    }
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if key in source:
            out[key] = int(source[key])
    # Geometry the kernels implement.
    for prefix in ("", "swa_"):
        heads = out[prefix + "num_attention_heads"]
        kv = out[prefix + "num_key_value_heads"]
        d = out[prefix + "head_dim"]
        vd = out[prefix + "v_head_dim"]
        rotary = out[prefix + "rotary_dim"]
        if heads % kv or d % 2 or vd % 2 or rotary % 2 or rotary > d:
            raise ValueError(f"InfiX {prefix or 'full'} attention geometry is invalid")
    if out["rotary_dim"] != out["swa_rotary_dim"]:
        raise ValueError("this engine assumes one rotary width across both attention kinds")
    if out["hidden_size"] % 32 or out["moe_intermediate_size"] % 32 or \
            out["shared_expert_intermediate_size"] % 32 or out["intermediate_size"] % 32:
        raise ValueError("InfiX widths must be multiples of the 32-value MXFP4 block")
    if out["num_experts_per_tok"] > out["num_experts"]:
        raise ValueError("more experts per token than experts")
    return out


def _load_resources(root: Path, vocab: int, overrides: dict):
    references, payloads = {}, {}
    tokenizer_config = json.loads((root / "tokenizer_config.json").read_text())
    for role in RESOURCES:
        if role in overrides:
            path = Path(overrides[role])
            data = path.read_bytes()
        elif role == "chat_template.jinja":
            template = tokenizer_config.get("chat_template")
            if not isinstance(template, str) or not template:
                raise ValueError(f"{root}: tokenizer_config.json has no chat_template")
            data = template.encode("utf-8")
        else:
            path = root / role
            data = path.read_bytes()
        if not data:
            raise ValueError(f"{role}: resource is empty")
        object_id = f"resource/text/{role}"
        references[role] = object_id
        payloads[object_id] = data
    tokenizer = json.loads(payloads["resource/text/tokenizer.json"])
    tc = json.loads(payloads["resource/text/tokenizer_config.json"])
    count, special = token_domain(tokenizer, tc, vocab)
    return references, payloads, count, special


def expert_source(store: SafetensorsSource, name: str, scale_name: str, experts: int,
                  rows: int, cols: int, consumed: set) -> LogicalSource:
    """One projection's per-expert MXFP4 tensors as a logical [experts * rows, cols] matrix."""
    if cols % 32 or cols % 2:
        raise ValueError(f"{name}: columns must be a multiple of 32")
    info = store.describe(name)
    sinfo = store.describe(scale_name)
    if info.dtype != "U8" or info.shape != (experts, rows, cols // 2):
        raise ValueError(f"{name}: expected U8 {(experts, rows, cols // 2)}, got "
                         f"{info.dtype} {info.shape}")
    if sinfo.dtype != "U8" or sinfo.shape != (experts, rows, cols // 32):
        raise ValueError(f"{scale_name}: expected U8 {(experts, rows, cols // 32)}, got "
                         f"{sinfo.dtype} {sinfo.shape}")
    consumed.add(name)
    consumed.add(scale_name)

    def encoded_block_reader(local_begin, local_end):
        """Rows [local_begin, local_end) of the flat [experts * rows] bank, in ggml blocks."""
        out = np.empty((local_end - local_begin, cols // 32 * 17), dtype=np.uint8)
        cursor = 0
        row = local_begin
        while row < local_end:
            expert, within = divmod(row, rows)
            n = min(rows - within, local_end - row)
            for key, width, target in ((name, cols // 2, "codes"),
                                       (scale_name, cols // 32, "scales")):
                base = (expert * rows + within) * width
                data = store.read_flat(key, base, base + n * width).numpy().reshape(n, width)
                if target == "codes":
                    codes = data
                else:
                    scales = data
            out[cursor:cursor + n] = pack_mxfp4(codes, scales)
            cursor += n
            row += n
        return out

    def read_encoded(begin, end):
        blocks = encoded_block_reader(begin, end)
        return EncodedRows("gguf_mxfp4", torch.from_numpy(blocks),
                           torch.empty(0, dtype=torch.float16))

    def read_values(begin, end):
        k = cols
        first, last = begin // k, -(-end // k)
        floats = dequantize_mxfp4(encoded_block_reader(first, last)).reshape(-1)
        return torch.from_numpy(floats[begin - first * k:end - first * k].astype(np.float32))

    return LogicalSource((experts * rows, cols), name, read_values, read_encoded)


def gate_up_source(store: SafetensorsSource, layer: int, experts: int, width: int,
                   hidden: int, consumed: set) -> LogicalSource:
    """The [gate; up] bank: expert e's gate rows then its up rows."""
    gate = expert_source(store, f"model.layers.{layer}.moe.gate_proj.weight",
                         f"model.layers.{layer}.moe.gate_proj.weight_scale",
                         experts, width, hidden, consumed)
    up = expert_source(store, f"model.layers.{layer}.moe.up_proj.weight",
                       f"model.layers.{layer}.moe.up_proj.weight_scale",
                       experts, width, hidden, consumed)
    per = 2 * width
    n = experts * per

    def spans(begin, end):
        """Yield (source, local_begin, local_end, out_offset) for logical rows [begin,end)."""
        row = begin
        while row < end:
            expert, within = divmod(row, per)
            side = gate if within < width else up
            local = within if within < width else within - width
            nrows = min(width - local, end - row)
            yield side, expert * width + local, expert * width + local + nrows, row - begin
            row += nrows

    def read_values(begin, end):
        out = torch.empty((end - begin) * hidden, dtype=torch.float32)
        for side, a, b, at in spans(begin, end):
            out[at * hidden:(at + b - a) * hidden] = side.values(a * hidden, b * hidden)
        return out

    def read_encoded(begin, end):
        out = np.empty((end - begin, hidden // 32 * 17), dtype=np.uint8)
        for side, a, b, at in spans(begin, end):
            out[at:at + b - a] = side.read_encoded(a, b).codes.numpy()
        return EncodedRows("gguf_mxfp4", torch.from_numpy(out),
                           torch.empty(0, dtype=torch.float16))

    return LogicalSource((n, hidden), f"layers.{layer}.moe.gate_up", read_values, read_encoded)


def build_model(base: SafetensorsSource, *, resource_overrides=None) -> Model:
    config = text_config(dict(base.config))
    h, vocab = config["hidden_size"], config["vocab_size"]
    references, payloads, count, special = _load_resources(
        base.root, vocab, dict(resource_overrides or {}))
    model = Model({"text": {"config": config, "resources": references}}, resources=payloads,
                  token_count=count, special_token_ids=special)
    consumed: set[str] = set()

    def matrix(name, tensor, shape, inputs=(), direct="bf16"):
        if base.describe(tensor).shape != tuple(shape):
            raise ValueError(f"{tensor}: source shape {base.describe(tensor).shape} differs from "
                             f"logical {shape}")
        consumed.add(tensor)
        model.add(Parameter(name, tuple(shape), tensor_source(base, tensor, tuple(shape)),
                            inputs=tuple(inputs), direct_format=direct))

    def vector(name, tensor, shape, direct="fp32"):
        if base.describe(tensor).shape != tuple(shape):
            raise ValueError(f"{tensor}: source shape {base.describe(tensor).shape} differs from "
                             f"logical {shape}")
        consumed.add(tensor)
        model.add(Parameter(name, tuple(shape), tensor_source(base, tensor, tuple(shape)),
                            direct_format=direct))

    matrix("text/token_embedding", "model.embed_tokens.weight", (vocab, h))
    matrix("text/output_head", "lm_head.weight", (vocab, h))
    vector("text/final_norm", "model.norm.weight", (h,))
    e = config["num_experts"]
    w = config["moe_intermediate_size"]
    s = config["shared_expert_intermediate_size"]
    for i in range(config["num_hidden_layers"]):
        src = f"model.layers.{i}."
        p = f"text/layers/{i}/"
        a = p + "attention/"
        sliding = config["layer_types"][i] == "sliding_attention"
        heads = config["swa_num_attention_heads" if sliding else "num_attention_heads"]
        kv = config["swa_num_key_value_heads" if sliding else "num_key_value_heads"]
        d = config["swa_head_dim" if sliding else "head_dim"]
        vd = config["swa_v_head_dim" if sliding else "v_head_dim"]
        matrix(a + "query", src + "self_attn.q_proj.weight", (heads * d, h))
        matrix(a + "key", src + "self_attn.k_proj.weight", (kv * d, h))
        matrix(a + "value", src + "self_attn.v_proj.weight", (kv * vd, h))
        matrix(a + "output", src + "self_attn.o_proj.weight", (h, heads * vd))
        vector(a + "query_norm", src + "self_attn.q_norm.weight", (d,))
        vector(a + "key_norm", src + "self_attn.k_norm.weight", (d,))
        vector(a + "sinks", src + "self_attn.softmax_offset", (heads,))
        vector(p + "input_norm", src + "input_layernorm.weight", (h,))
        vector(p + "ffn_norm", src + "post_attention_layernorm.weight", (h,))
        if i < config["dense_layers"]:
            width = config["intermediate_size"]
            matrix(p + "mlp/gate", src + "mlp.gate_proj.weight", (width, h))
            matrix(p + "mlp/up", src + "mlp.up_proj.weight", (width, h))
            matrix(p + "mlp/down", src + "mlp.down_proj.weight", (h, width))
            continue
        m = p + "moe/"
        vector(m + "router", src + "moe.gate.weight", (e, h))
        vector(m + "router_bias", src + "moe.router_bias", (e,))
        consumed.add(src + "moe.gate_proj.weight")
        consumed.add(src + "moe.up_proj.weight")
        consumed.add(src + "moe.down_proj.weight")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            consumed.add(src + f"moe.{proj}.weight")
            consumed.add(src + f"moe.{proj}.weight_scale")
        # gate_up source reads the tensors itself; remove the names consumed by it from the check
        # and register it directly.
        consumed.discard(src + "moe.gate_proj.weight")
        consumed.discard(src + "moe.gate_proj.weight_scale")
        consumed.discard(src + "moe.up_proj.weight")
        consumed.discard(src + "moe.up_proj.weight_scale")
        consumed.discard(src + "moe.down_proj.weight")
        consumed.discard(src + "moe.down_proj.weight_scale")
        gate_up = gate_up_source(base, i, e, w, h, consumed)
        down = expert_source(base, src + "moe.down_proj.weight",
                             src + "moe.down_proj.weight_scale", e, h, w, consumed)
        model.add(Parameter(m + "gate_up", gate_up.shape, gate_up, inputs=(m + "input",),
                            direct_format="gguf_mxfp4", residency="experts"))
        model.add(Parameter(m + "down", down.shape, down, inputs=(m + "product",),
                            direct_format="gguf_mxfp4", residency="experts"))
        matrix(m + "shared_gate", src + "share_expert.gate_proj.weight", (s, h))
        matrix(m + "shared_up", src + "share_expert.up_proj.weight", (s, h))
        matrix(m + "shared_down", src + "share_expert.down_proj.weight", (h, s))
    missing = sorted(name for name in base.weight_map
                     if not name.startswith("dflash/") and name not in consumed)
    if missing:
        raise ValueError(f"unexpected source tensors: {missing[:8]}"
                         + (f" and {len(missing) - 8} more" if len(missing) > 8 else ""))
    return model


def source_tensors(config: dict) -> dict[str, list[str]]:
    """The checkpoint tensors each logical parameter reads, for a streaming converter."""
    h, vocab = config["hidden_size"], config["vocab_size"]
    out: dict[str, list[str]] = {
        "text/token_embedding": ["model.embed_tokens.weight"],
        "text/output_head": ["lm_head.weight"],
        "text/final_norm": ["model.norm.weight"],
    }
    e = config["num_experts"]
    for i in range(config["num_hidden_layers"]):
        src = f"model.layers.{i}."
        p = f"text/layers/{i}/"
        a = p + "attention/"
        out[a + "query"] = [src + "self_attn.q_proj.weight"]
        out[a + "key"] = [src + "self_attn.k_proj.weight"]
        out[a + "value"] = [src + "self_attn.v_proj.weight"]
        out[a + "output"] = [src + "self_attn.o_proj.weight"]
        out[a + "query_norm"] = [src + "self_attn.q_norm.weight"]
        out[a + "key_norm"] = [src + "self_attn.k_norm.weight"]
        out[a + "sinks"] = [src + "self_attn.softmax_offset"]
        out[p + "input_norm"] = [src + "input_layernorm.weight"]
        out[p + "ffn_norm"] = [src + "post_attention_layernorm.weight"]
        if i < config["dense_layers"]:
            out[p + "mlp/gate"] = [src + "mlp.gate_proj.weight"]
            out[p + "mlp/up"] = [src + "mlp.up_proj.weight"]
            out[p + "mlp/down"] = [src + "mlp.down_proj.weight"]
            continue
        m = p + "moe/"
        out[m + "router"] = [src + "moe.gate.weight"]
        out[m + "router_bias"] = [src + "moe.router_bias"]
        out[m + "gate_up"] = [src + "moe.gate_proj.weight", src + "moe.gate_proj.weight_scale",
                              src + "moe.up_proj.weight", src + "moe.up_proj.weight_scale"]
        out[m + "down"] = [src + "moe.down_proj.weight", src + "moe.down_proj.weight_scale"]
        out[m + "shared_gate"] = [src + "share_expert.gate_proj.weight"]
        out[m + "shared_up"] = [src + "share_expert.up_proj.weight"]
        out[m + "shared_down"] = [src + "share_expert.down_proj.weight"]
    return out


def infix_v1(model, recipe, sources):
    """Keep every stored format: experts as gguf_mxfp4 rows, BF16 matrices, FP32 vectors."""
    if model.config.get("architectures") != list(ARCHITECTURES):
        raise ValueError("the infix_v1 recipe requires an InfiX-V1 model")
    for name, parameter in model.parameters.items():
        if parameter.direct_format == "gguf_mxfp4":
            recipe.assign(name, format="gguf_mxfp4", method=import_encoded,
                          source=parameter.source, activation_policy="A16Only")
        elif parameter.direct_format == "fp32":
            recipe.assign(name, format="fp32", method=cast_direct, source=parameter.source)
        elif parameter.direct_format == "bf16":
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source)
        else:
            raise ValueError(f"{name}: unsupported stored format {parameter.direct_format}")


RECIPES = {"infix_v1": infix_v1}
