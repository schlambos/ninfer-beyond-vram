"""KRAFTON Raon-1 Mini (Raon1MiniForCausalLM) from an official GGUF plus optional Q8_0 DFlash2 GGUF.

Adapted from tools/convert/hy4_flash.py (GGUF MoE block preservation & per-expert gate/up packing)
and tools/convert/muse_glimmer.py (DFlash2 component packaging).

    python -m tools.convert --model HF_DIR --recipe raon1_gguf \
        --source gguf=raon-1-mini-Q6_K.gguf \
        [--source dflash2=dflash-raon-1-mini-Q8_0.gguf] \
        --components text,dflash2 --out raon-1-mini-Q6_K.ninfer

Preserves every official GGUF tensor block bit-for-bit via import_encoded (zero requantization),
validates all 736 target tensors and 81 DFlash2 tensors against the pinned Raon-1 Mini geometry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .gguf_blocks import GGUF_FORMATS_BY_TYPE, block_source, rows
from .hy4_flash import _load_resources, _stacked
from .methods import cast_direct, import_encoded
from .model import LogicalSource
from .sources.gguf import GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source, select_rows

ARCHITECTURES = ("Raon1MiniForCausalLM",)
CANONICAL_ARCHITECTURE = "Raon1MiniForCausalLM"
DFLASH2_ARCHITECTURE = "DFlash2DraftModel"
COMPONENTS = ("text", "dflash2")
P = "raon1."
SIGMOID_GATING = 2
EXPECTED_TARGET_TENSORS = 736
EXPECTED_DFLASH2_TENSORS = 81


def _int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Raon-1 config: {name} must be a positive integer, got {value!r}")
    return value


def _real(value, name: str) -> float:
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"Raon-1 config: {name} must be a finite number, got {value!r}")
    return float(value)


def text_config(source: dict) -> dict:
    """Normalize KRAFTON/Raon-1-mini HF config.json into NInfer artifact config."""
    if not isinstance(source, dict) or (source.get("architectures") or [None])[0] not in ARCHITECTURES:
        raise ValueError("Raon-1 converter requires a Raon1MiniForCausalLM config.json")
    out: dict = {
        "architectures": [CANONICAL_ARCHITECTURE],
        "model_type": "raon1_mini",
    }
    for key in (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim",
        "vocab_size", "max_position_embeddings", "intermediate_size",
        "first_k_dense_replace", "num_experts", "num_experts_per_token",
        "moe_intermediate_size", "num_shared_experts",
        "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "v_head_dim", "raon_mhc_streams",
    ):
        out[key] = _int(source.get(key), key)

    out["rms_norm_eps"] = _real(source.get("rms_norm_eps", 1e-5), "rms_norm_eps")
    out["mla_latent_norm_eps"] = _real(source.get("mla_latent_norm_eps", 1e-6), "mla_latent_norm_eps")
    out["mhc_eps"] = _real(source.get("mhc_eps", 1e-5), "mhc_eps")
    out["mhc_magnitude"] = _real(source.get("mhc_magnitude", 2.0), "mhc_magnitude")
    out["situ_beta"] = _real(source.get("activation_situ_beta", 4.0), "activation_situ_beta")
    out["situ_linear_beta"] = _real(source.get("activation_situ_linear_beta", 25.0), "activation_situ_linear_beta")
    out["routed_scaling_factor"] = _real(source.get("routed_scaling_factor", 1.0), "routed_scaling_factor")
    out["tie_word_embeddings"] = False

    rda = source.get("rda_config") or {}
    out["rda_num_heads"] = _int(rda.get("num_heads", out["num_attention_heads"]), "rda_config.num_heads")
    out["rda_head_dim"] = _int(rda.get("head_dim", out["head_dim"]), "rda_config.head_dim")
    out["rda_conv_kernel"] = _int(rda.get("conv_kernel_size", 4), "rda_config.conv_kernel_size")
    out["rda_gate_lower_bound"] = _real(rda.get("gate_lower_bound", -5.0), "rda_config.gate_lower_bound")
    out["rda_time_step_rank"] = _int(rda.get("time_step_rank", out["rda_head_dim"]), "rda_config.time_step_rank")

    # HF config uses 1-based layer indices for rda_layers and mla_layers; normalize to 0-based.
    n_layers = out["num_hidden_layers"]
    mla_0 = sorted(int(i) - 1 for i in rda.get("mla_layers", []))
    rda_0 = sorted(int(i) - 1 for i in rda.get("rda_layers", []))
    if len(mla_0) + len(rda_0) != n_layers or set(mla_0) & set(rda_0) or set(mla_0) | set(rda_0) != set(range(n_layers)):
        raise ValueError(f"Raon-1 config: rda_layers/mla_layers do not partition 0..{n_layers - 1}")
    out["layer_types"] = ["mla" if i in mla_0 else "rda" for i in range(n_layers)]
    out["mla_layers"] = mla_0
    out["rda_layers"] = rda_0

    steer = source.get("reasoning_effort_steering") or {}
    out["effort_layers"] = [int(i) for i in steer.get("layers", [12, 14, 16, 18, 20])]
    out["effort_default"] = str(steer.get("default", "high"))
    # HF config alpha map (note: no-thinking uses 0.1 per modeling_raon1_mini.py NO_THINKING_ALPHA,
    # while explicit reasoning_effort overrides alpha; both are preserved cleanly).
    alphas = steer.get("alpha") or {"none": 0.0, "low": 0.3, "medium": 0.1, "high": 0.05, "xhigh": 0.02, "max": 0.0}
    out["effort_alpha"] = {str(k): float(v) for k, v in alphas.items()}
    out["no_thinking_alpha"] = 0.1
    return out


def validate_target_gguf(gguf: GGUFFile, config: dict) -> None:
    kv = gguf.kv
    if kv.get("general.architecture") != "raon1":
        raise ValueError(f"{gguf.path}: expected general.architecture == 'raon1', found {kv.get('general.architecture')!r}")
    if len(gguf.tensors) != EXPECTED_TARGET_TENSORS:
        raise ValueError(f"{gguf.path}: expected {EXPECTED_TARGET_TENSORS} tensors (final Raon-1 Mini), found {len(gguf.tensors)}")
    expected = {
        "block_count": config["num_hidden_layers"],
        "embedding_length": config["hidden_size"],
        "feed_forward_length": config["intermediate_size"],
        "attention.head_count": config["num_attention_heads"],
        "attention.q_lora_rank": config["q_lora_rank"],
        "attention.kv_lora_rank": config["kv_lora_rank"],
        "attention.key_length_mla": config["qk_nope_head_dim"] + config["qk_rope_head_dim"],
        "attention.value_length_mla": config["v_head_dim"],
        "rope.dimension_count": config["qk_rope_head_dim"],
        "leading_dense_block_count": config["first_k_dense_replace"],
        "expert_count": config["num_experts"],
        "expert_used_count": config["num_experts_per_token"],
        "expert_feed_forward_length": config["moe_intermediate_size"],
        "expert_shared_count": config["num_shared_experts"],
        "expert_gating_func": SIGMOID_GATING,
        "expert_weights_norm": True,
        "hyper_connection.count": config["raon_mhc_streams"],
        "kda.head_dim": config["rda_head_dim"],
        "ssm.conv_kernel": config["rda_conv_kernel"],
        "ssm.time_step_rank": config["rda_time_step_rank"],
        "vocab_size": config["vocab_size"],
    }
    for key, value in expected.items():
        if kv.get(P + key) != value:
            raise ValueError(f"{gguf.path}: {P}{key} is {kv.get(P + key)!r}, expected {value!r}")
    hckv = [int(x) for x in kv.get(P + "attention.head_count_kv", [])]
    expected_hckv = [1 if t == "mla" else 0 for t in config["layer_types"]]
    if hckv != expected_hckv:
        raise ValueError(f"{gguf.path}: head_count_kv {hckv} disagrees with layer_types")
    # Update exact GGUF epsilons/steering metadata into config
    config["rms_norm_eps"] = float(kv[P + "attention.layer_norm_rms_epsilon"])
    config["mla_latent_norm_eps"] = float(kv[P + "attention.latent_norm_rms_epsilon"])
    config["mhc_eps"] = float(kv[P + "hyper_connection.epsilon"])
    config["mhc_magnitude"] = float(kv[P + "hyper_connection.magnitude"])
    config["situ_beta"] = float(kv[P + "activation.situ_beta"])
    config["situ_linear_beta"] = float(kv[P + "activation.situ_linear_beta"])
    config["rda_gate_lower_bound"] = float(kv[P + "kda.gate_lower_bound"])
    gguf_steer_layers = [int(x) for x in kv[P + "reasoning_effort.layers"]]
    if gguf_steer_layers != config["effort_layers"]:
        raise ValueError(f"{gguf.path}: reasoning_effort.layers {gguf_steer_layers} != {config['effort_layers']}")
    names = [str(x) for x in kv[P + "reasoning_effort.names"]]
    alphas = [float(x) for x in kv[P + "reasoning_effort.alpha"]]
    for nm, al in zip(names, alphas):
        config["effort_alpha"][nm] = al
    config["effort_default"] = str(kv[P + "reasoning_effort.default"])


def dflash2_config_from_gguf(draft: GGUFFile, text_cfg: dict) -> dict:
    kv = draft.kv
    if kv.get("general.architecture") != "dflash":
        raise ValueError(f"{draft.path}: expected general.architecture == 'dflash'")
    if len(draft.tensors) != EXPECTED_DFLASH2_TENSORS:
        raise ValueError(f"{draft.path}: expected {EXPECTED_DFLASH2_TENSORS} tensors, found {len(draft.tensors)}")
    h = int(kv["dflash.embedding_length"])
    tgt_h = int(kv["dflash.target_hidden_size"])
    if h != text_cfg["hidden_size"]:
        raise ValueError(f"{draft.path}: hidden_size {h} != target {text_cfg['hidden_size']}")
    if tgt_h != text_cfg["raon_mhc_streams"] * h:
        raise ValueError(f"{draft.path}: target_hidden_size {tgt_h} != {text_cfg['raon_mhc_streams']}*{h}")
    # GGUF dflash.target_layers stores 1-based layer-input indices [2, 7, 12, 17, 22] (input to
    # 0-based layer 2 == output after 0-based layer 1), matching HF target_layer_ids [1, 6, 11, 16, 21].
    gguf_taps = [int(x) for x in kv["dflash.target_layers"]]
    target_layer_ids = [t - 1 for t in gguf_taps]
    if any(t < 0 or t >= text_cfg["num_hidden_layers"] for t in target_layer_ids):
        raise ValueError(f"{draft.path}: invalid target_layers {gguf_taps}")
    return {
        "architectures": [DFLASH2_ARCHITECTURE],
        "model_type": "raon1_dflash2",
        "hidden_size": h,
        "intermediate_size": int(kv["dflash.feed_forward_length"]),
        "num_hidden_layers": int(kv["dflash.block_count"]),
        "num_attention_heads": int(kv["dflash.attention.head_count"]),
        "num_key_value_heads": int(kv["dflash.attention.head_count_kv"]),
        "head_dim": int(kv["dflash.attention.key_length"]),
        "vocab_size": text_cfg["vocab_size"],
        "num_target_layers": text_cfg["num_hidden_layers"],
        "target_streams_per_layer": text_cfg["raon_mhc_streams"],
        "block_size": int(kv["dflash.block_size"]),
        "sliding_window": int(kv["dflash.attention.sliding_window"]),
        "rms_norm_eps": float(kv["dflash.attention.layer_norm_rms_epsilon"]),
        "rope_theta": float(kv["dflash.rope.freq_base"]),
        "target_layer_ids": target_layer_ids,
        "mask_token_id": int(kv["tokenizer.ggml.mask_token_id"]),
        "conv_kernel_size": int(kv["dflash.conv_kernel_size"]),
        "conv_group_size": int(kv["dflash.conv_group_size"]),
        "selector_rank": int(kv["dflash.selector_rank"]),
        "selector_top_k": int(kv["dflash.selector_top_k"]),
        "selector_softcap": 0.0,
    }


def _direct_f32(gguf: GGUFFile, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
    info = gguf.info(tensor)
    if info.type_name not in ("F32", "BF16", "F16"):
        raise ValueError(f"{tensor}: expected float tensor, found {info.type_name}")
    values = gguf.read_direct(tensor).astype(np.float32).reshape(shape)
    return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor)


def _direct_bf16(gguf: GGUFFile, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
    info = gguf.info(tensor)
    if info.type_name not in ("F32", "BF16", "F16"):
        raise ValueError(f"{tensor}: expected float tensor, found {info.type_name}")
    values = gguf.read_direct(tensor).astype(np.float32).reshape(shape)
    return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor)


def _matrix_or_direct(gguf: GGUFFile, tensor: str, shape: tuple[int, int]) -> tuple[LogicalSource, str | None]:
    info = gguf.info(tensor)
    stored = (int(np.prod(info.shape[:-1])), info.shape[-1])
    if stored != shape:
        raise ValueError(f"{tensor}: stored {info.shape}, expected rows x columns {shape}")
    if info.type_id in GGUF_FORMATS_BY_TYPE:
        return block_source(gguf, tensor, shape, rows()), None
    if info.type_name in ("BF16", "F16", "F32"):
        values = gguf.read_direct(tensor).astype(np.float32).reshape(shape)
        return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor), "bf16"
    raise ValueError(f"{tensor}: unsupported tensor type {info.type_name}")


def _expert_gate_up(gguf: GGUFFile, layer: int, experts: int, width: int, hidden: int) -> LogicalSource:
    g = f"blk.{layer}."
    gate, df_g = _matrix_or_direct(gguf, g + "ffn_gate_exps.weight", (experts * width, hidden))
    up, df_u = _matrix_or_direct(gguf, g + "ffn_up_exps.weight", (experts * width, hidden))
    if df_g is not None or df_u is not None:
        raise ValueError(f"{g}: routed experts must be stored in GGUF blocks")
    if gguf.info(g + "ffn_gate_exps.weight").type_id != gguf.info(g + "ffn_up_exps.weight").type_id:
        raise ValueError(f"{g}: expert gate and up banks differ in format")
    both = _stacked([gate, up], f"{g}ffn_gate_exps+ffn_up_exps")
    up_base = experts * width
    spans = []
    for e in range(experts):
        spans += [(e * width, (e + 1) * width), (up_base + e * width, up_base + (e + 1) * width)]
    return select_rows(both, tuple(spans))


def build_model(base, gguf: GGUFFile, *, components=("text",), dflash2: GGUFFile | None = None,
                resource_overrides=None):
    from .model import Model, Parameter

    selected = tuple(components)
    if selected[0] != "text" or len(set(selected)) != len(selected) or not set(selected) <= set(COMPONENTS):
        raise ValueError("Raon-1 converts --components text or text,dflash2")
    if "dflash2" in selected and dflash2 is None:
        raise ValueError("--components text,dflash2 requires --source dflash2=FILE.gguf")

    config = text_config(base.config)
    validate_target_gguf(gguf, config)

    refs, payloads, token_count, special_ids = _load_resources(
        base.root, config["vocab_size"], dict(resource_overrides or {}))
    comp_records: dict = {"text": {"config": config, "resources": refs}}
    draft_cfg = None
    if "dflash2" in selected:
        assert dflash2 is not None
        draft_cfg = dflash2_config_from_gguf(dflash2, config)
        comp_records["dflash2"] = {"config": draft_cfg, "target": "text"}

    model = Model(comp_records, resources=payloads, token_count=token_count, special_token_ids=special_ids)

    h = config["hidden_size"]
    vocab = config["vocab_size"]
    hc = config["raon_mhc_streams"]
    hc_out = 2 * hc + (hc - 1) * (hc - 1)  # 4 + 4 + 9 = 17
    n_heads = config["num_attention_heads"]
    rda_dim = config["rda_num_heads"] * config["rda_head_dim"]  # 5120
    conv_k = config["rda_conv_kernel"]  # 4
    dt_rank = config["rda_time_step_rank"]  # 128
    q_lora = config["q_lora_rank"]  # 576
    kv_lora = config["kv_lora_rank"]  # 512
    qk_nope = config["qk_nope_head_dim"]  # 128
    qk_extra = config["qk_rope_head_dim"]  # 64
    v_dim = config["v_head_dim"]  # 128
    steer_set = set(config["effort_layers"])

    consumed_target: set[str] = set()

    def matrix(name: str, tensor: str | None, shape: tuple[int, int], inputs=(), source=None,
               gguf_file: GGUFFile = gguf, residency: str = "text"):
        if source is not None:
            model.add(Parameter(name, shape, source, inputs=tuple(inputs)))
        else:
            assert tensor is not None
            if gguf_file is gguf:
                consumed_target.add(tensor)
            src, df = _matrix_or_direct(gguf_file, tensor, shape)
            model.add(Parameter(name, shape, src, inputs=tuple(inputs), direct_format=df))

    def vector_f32(name: str, tensor: str, shape: tuple[int, ...], gguf_file: GGUFFile = gguf):
        if gguf_file is gguf:
            consumed_target.add(tensor)
        model.add(Parameter(name, shape, _direct_f32(gguf_file, tensor, shape), direct_format="fp32"))

    def vector_bf16(name: str, tensor: str, shape: tuple[int, ...], gguf_file: GGUFFile = gguf):
        if gguf_file is gguf:
            consumed_target.add(tensor)
        model.add(Parameter(name, shape, _direct_bf16(gguf_file, tensor, shape), direct_format="bf16"))

    head_inputs = ("text/final_hidden", "dflash2/final_hidden") if draft_cfg is not None else ("text/final_hidden",)
    matrix("text/token_embedding", "token_embd.weight", (vocab, h))
    matrix("text/output_head", "output.weight", (vocab, h), head_inputs)
    vector_f32("text/final_norm", "output_norm.weight", (h,))

    for i in range(config["num_hidden_layers"]):
        g, p = f"blk.{i}.", f"text/layers/{i}/"
        # mHC sites
        matrix(p + "hc_attn/fn", g + "hc_attn_fn.weight", (hc_out, hc * h))
        vector_f32(p + "hc_attn/base", g + "hc_attn_base.weight", (hc_out,))
        vector_f32(p + "hc_attn/scale", g + "hc_attn_scale.weight", (4,))
        matrix(p + "hc_ffn/fn", g + "hc_ffn_fn.weight", (hc_out, hc * h))
        vector_f32(p + "hc_ffn/base", g + "hc_ffn_base.weight", (hc_out,))
        vector_f32(p + "hc_ffn/scale", g + "hc_ffn_scale.weight", (4,))

        vector_f32(p + "input_norm", g + "attn_norm.weight", (h,))
        vector_f32(p + "ffn_norm", g + "ffn_norm.weight", (h,))

        a = p + "attention/"
        if config["layer_types"][i] == "rda":
            matrix(a + "q", g + "attn_q.weight", (rda_dim, h), (p + "attn_input",))
            matrix(a + "k", g + "attn_k.weight", (rda_dim, h), (p + "attn_input",))
            matrix(a + "v", g + "attn_v.weight", (rda_dim, h), (p + "attn_input",))
            matrix(a + "output", g + "attn_output.weight", (h, rda_dim), (a + "gated_out",))
            vector_f32(a + "conv_q", g + "ssm_conv1d_q.weight", (rda_dim, conv_k))
            vector_f32(a + "conv_k", g + "ssm_conv1d_k.weight", (rda_dim, conv_k))
            vector_f32(a + "conv_v", g + "ssm_conv1d_v.weight", (rda_dim, conv_k))
            matrix(a + "f_a", g + "ssm_f_a.weight", (dt_rank, h), (p + "attn_input",))
            matrix(a + "f_b", g + "ssm_f_b.weight", (rda_dim, dt_rank), (a + "f_a_out",))
            vector_f32(a + "dt_bias", g + "ssm_dt.bias", (rda_dim,))
            vector_f32(a + "ssm_a", g + "ssm_a", (config["rda_num_heads"],))
            matrix(a + "beta", g + "ssm_beta.weight", (config["rda_num_heads"], h), (p + "attn_input",))
            matrix(a + "rda", g + "ssm_rda.weight", (config["rda_num_heads"], h), (p + "attn_input",))
            matrix(a + "g", g + "ssm_g.weight", (rda_dim, h), (p + "attn_input",))
            vector_f32(a + "o_norm", g + "ssm_norm.weight", (config["rda_head_dim"],))
        else:
            matrix(a + "q_a", g + "attn_q_a.weight", (q_lora, h), (p + "attn_input",))
            vector_f32(a + "q_a_norm", g + "attn_q_a_norm.weight", (q_lora,))
            matrix(a + "q_b", g + "attn_q_b.weight", (n_heads * (qk_nope + qk_extra), q_lora), (a + "q_a_out",))
            matrix(a + "kv_a_mqa", g + "attn_kv_a_mqa.weight", (kv_lora + qk_extra, h), (p + "attn_input",))
            vector_f32(a + "kv_a_norm", g + "attn_kv_a_norm.weight", (kv_lora,))
            matrix(a + "k_b", g + "attn_k_b.weight", (n_heads * kv_lora, qk_nope))
            matrix(a + "v_b", g + "attn_v_b.weight", (n_heads * v_dim, kv_lora))
            matrix(a + "gate", g + "attn_gate.weight", (n_heads * v_dim, h), (p + "attn_input",))
            matrix(a + "output", g + "attn_output.weight", (h, n_heads * v_dim), (a + "gated_out",))

        if i < config["first_k_dense_replace"]:
            w = config["intermediate_size"]
            matrix(p + "mlp/gate", g + "ffn_gate.weight", (w, h), (p + "mlp_input",))
            matrix(p + "mlp/up", g + "ffn_up.weight", (w, h), (p + "mlp_input",))
            matrix(p + "mlp/down", g + "ffn_down.weight", (h, w), (p + "mlp_product",))
        else:
            e = config["num_experts"]
            w = config["moe_intermediate_size"]
            s = w * config["num_shared_experts"]
            m = p + "moe/"
            vector_f32(m + "router", g + "ffn_gate_inp.weight", (e, h))
            vector_f32(m + "router_bias", g + "exp_probs_b.bias", (e,))
            consumed_target.add(g + "ffn_gate_exps.weight")
            consumed_target.add(g + "ffn_up_exps.weight")
            matrix(m + "gate_up", None, (e * 2 * w, h), (m + "input",),
                   _expert_gate_up(gguf, i, e, w, h))
            matrix(m + "down", g + "ffn_down_exps.weight", (e * h, w), (m + "product",))
            matrix(m + "shared_gate", g + "ffn_gate_shexp.weight", (s, h), (m + "input",))
            matrix(m + "shared_up", g + "ffn_up_shexp.weight", (s, h), (m + "input",))
            matrix(m + "shared_down", g + "ffn_down_shexp.weight", (h, s), (m + "shared_product",))
            if i in steer_set:
                vector_f32(m + "effort_steer", g + "ffn_effort_steer.weight", (h,))

    missing = set(gguf.tensors) - consumed_target
    if missing:
        raise ValueError(f"{gguf.path}: unconsumed target tensors: {sorted(missing)[:10]}")

    if draft_cfg is not None:
        assert dflash2 is not None
        consumed_draft: set[str] = set()
        dh = draft_cfg["hidden_size"]
        dd = draft_cfg["head_dim"]
        dq = draft_cfg["num_attention_heads"] * dd
        dkv = draft_cfg["num_key_value_heads"] * dd
        dinner = draft_cfg["intermediate_size"]
        drank = draft_cfg["selector_rank"]
        dtaps = len(draft_cfg["target_layer_ids"])
        dstreams = draft_cfg["target_streams_per_layer"]
        dconv = draft_cfg["conv_kernel_size"]
        dcoeff = 2 * dconv * (dh // draft_cfg["conv_group_size"])
        n = "dflash2/"

        def dmatrix(name: str, tensor: str, shape: tuple[int, int], inputs=()):
            consumed_draft.add(tensor)
            matrix(name, tensor, shape, inputs, gguf_file=dflash2, residency="dflash2")

        def dbf16(name: str, tensor: str, shape: tuple[int, ...]):
            consumed_draft.add(tensor)
            vector_bf16(name, tensor, shape, gguf_file=dflash2)

        dmatrix(n + "feature_projection", "fc.weight", (dh, dtaps * dstreams * dh), (n + "target_features",))
        dbf16(n + "context_norm", "enc.output_norm.weight", (dh,))
        dbf16(n + "final_norm", "output_norm.weight", (dh,))
        dmatrix(n + "candidate_selector/hidden_projection", "selector_hidden.weight", (drank, dh), (n + "final_hidden",))
        dmatrix(n + "candidate_selector/predecessor_codebook", "selector_predecessor.weight", (vocab, drank))
        dmatrix(n + "candidate_selector/successor_codebook", "selector_successor.weight", (vocab, drank))

        for l in range(draft_cfg["num_hidden_layers"]):
            dg, dp = f"blk.{l}.", f"{n}layers/{l}/"
            da = dp + "attention/"
            dbf16(dp + "input_norm", dg + "attn_norm.weight", (dh,))
            dbf16(dp + "post_attention_norm", dg + "ffn_norm.weight", (dh,))
            dbf16(da + "query_norm", dg + "attn_q_norm.weight", (dd,))
            dbf16(da + "key_norm", dg + "attn_k_norm.weight", (dd,))
            dmatrix(da + "query", dg + "attn_q.weight", (dq, dh), (dp + "attention_input",))
            dmatrix(da + "key", dg + "attn_k.weight", (dkv, dh), (dp + "attention_input",))
            dmatrix(da + "value", dg + "attn_v.weight", (dkv, dh), (dp + "attention_input",))
            dmatrix(da + "output", dg + "attn_output.weight", (dh, dq), (da + "output_input",))
            dmatrix(dp + "mlp/gate", dg + "ffn_gate.weight", (dinner, dh), (dp + "mlp_input",))
            dmatrix(dp + "mlp/up", dg + "ffn_up.weight", (dinner, dh), (dp + "mlp_input",))
            dmatrix(dp + "mlp/down", dg + "ffn_down.weight", (dh, dinner), (dp + "mlp_product",))
            dbf16(dp + "attention_conv/base_kernel", dg + "attn_conv_base", (2, dconv, dh))
            dmatrix(dp + "attention_conv/kernel_projection", dg + "attn_conv_proj.weight", (dcoeff, dh), (dp + "attention_norm",))
            dbf16(dp + "mlp_conv/base_kernel", dg + "ffn_conv_base", (2, dconv, dh))
            dmatrix(dp + "mlp_conv/kernel_projection", dg + "ffn_conv_proj.weight", (dcoeff, dh), (dp + "mlp_norm",))

        missing_d = set(dflash2.tensors) - consumed_draft
        if missing_d:
            raise ValueError(f"{dflash2.path}: unconsumed DFlash2 tensors: {sorted(missing_d)[:10]}")

    return model


def raon1_gguf(model, recipe, sources):
    """Preserve every official GGUF block bit-for-bit; float vectors keep FP32 (target) or BF16 (dflash2)."""
    if model.components.get("text", {}).get("config", {}).get("architectures") != [CANONICAL_ARCHITECTURE]:
        raise ValueError("the raon1_gguf recipe requires a Raon-1 Mini model")
    formats = {}
    for name, parameter in model.parameters.items():
        if parameter.direct_format == "fp32" and not parameter.projection:
            recipe.assign(name, format="fp32", method=cast_direct, source=parameter.source)
            continue
        if parameter.source.read_encoded is None:
            formats[name] = "bf16"
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source,
                          **({"activation_policy": "A16Only"} if parameter.projection else {}))
            continue
        fmt = formats[name] = parameter.source.read_encoded(0, 1).format
        recipe.assign(name, format=fmt, method=import_encoded, source=parameter.source,
                      **({"activation_policy": "AllowA8"} if parameter.projection else {}))

    config = model.components["text"]["config"]
    for i in range(config["num_hidden_layers"]):
        p = f"text/layers/{i}/"
        pair = ([p + "mlp/gate", p + "mlp/up"] if i < config["first_k_dense_replace"]
                else [p + "moe/shared_gate", p + "moe/shared_up"])
        if formats.get(pair[0]) == formats.get(pair[1]) and formats.get(pair[0]) not in (None, "bf16"):
            recipe.group(pair)


RECIPES = {"raon1_gguf": raon1_gguf}
