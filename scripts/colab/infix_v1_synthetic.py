"""Write a tiny synthetic InfiX-V1-preview checkpoint for kernel and conversion checks.

The geometry is a miniature of the real model (two layers: one dense full-attention block and one
MoE sliding-window block) with the real release's tokenizer files, so the converter and engine can
be exercised on a few tens of MiB before the 121 GB checkpoint is downloaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

CONFIG = {
    "architectures": ["InfixV1ForCausalLM"],
    "model_type": "infix_v1",
    "torch_dtype": "bfloat16",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "swa_num_attention_heads": 8,
    "swa_num_key_value_heads": 4,
    "head_dim": 32,
    "v_head_dim": 16,
    "swa_head_dim": 64,
    "swa_v_head_dim": 32,
    "partial_rotary_factor": 0.5,
    "swa_partial_rotary_factor": 0.25,
    "rope_theta": 10000000.0,
    "swa_rope_theta": 50000.0,
    "num_hidden_layers": 2,
    "max_seq_len": 1024,
    "max_position_embeddings": 1024,
    "vocab_size": 129280,
    "rms_norm_eps": 1e-5,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "first_k_dense_replace": 1,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "routed_scaling_factor": 2.0,
    "use_moe_router_bias": True,
    "need_fp32_gate": True,
    "rope_fp32": True,
    "moe_router_weight_fp32": True,
    "layer_types": ["full_attention", "sliding_attention"],
    "sliding_window": 8,
    "qk_layernorm": True,
    "softmax_type": "learnable",
    "tie_word_embeddings": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "swiglu_limits": [16.0, 16.0],
    "swiglu_limits_shared": [16.0, 16.0],
}


def bf16(*shape, scale=0.02, generator=None):
    return (torch.randn(*shape, generator=generator, dtype=torch.float32) * scale).to(
        torch.bfloat16)


def pack_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    src = codes.reshape(*scales.shape, 16)
    blocks = np.empty((*scales.shape, 17), dtype=np.uint8)
    blocks[..., 0] = scales
    first, last = src[..., :8], src[..., 8:]
    blocks[..., 1::2] = (first & 15) | (last << 4)
    blocks[..., 2::2] = (first >> 4) | (last & 240)
    return blocks.reshape(len(codes), -1)


def mxp4_tensor(generator, experts: int, rows: int, cols: int):
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator,
                          dtype=torch.uint8)
    scales = torch.randint(120, 135, (experts, rows, cols // 32), generator=generator,
                          dtype=torch.uint8)
    return codes.contiguous(), scales.contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = dict(CONFIG)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        data = (args.tokenizer_dir / name).read_bytes()
        (out / name).write_bytes(data)
    gen = torch.Generator().manual_seed(1234)
    h, vocab = config["hidden_size"], config["vocab_size"]
    tensors = {
        "model.embed_tokens.weight": bf16(vocab, h, scale=0.05, generator=gen),
        "lm_head.weight": bf16(vocab, h, scale=0.05, generator=gen),
        "model.norm.weight": bf16(h, scale=0.05, generator=gen),
    }
    for i, kind in enumerate(config["layer_types"]):
        sliding = kind == "sliding_attention"
        heads = config["swa_num_attention_heads" if sliding else "num_attention_heads"]
        kv = config["swa_num_key_value_heads" if sliding else "num_key_value_heads"]
        d = config["swa_head_dim" if sliding else "head_dim"]
        vd = config["swa_v_head_dim" if sliding else "v_head_dim"]
        p = f"model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = bf16(h, scale=0.05, generator=gen)
        tensors[p + "post_attention_layernorm.weight"] = bf16(h, scale=0.05, generator=gen)
        tensors[p + "self_attn.q_proj.weight"] = bf16(heads * d, h, generator=gen)
        tensors[p + "self_attn.k_proj.weight"] = bf16(kv * d, h, generator=gen)
        tensors[p + "self_attn.v_proj.weight"] = bf16(kv * vd, h, generator=gen)
        tensors[p + "self_attn.o_proj.weight"] = bf16(h, heads * vd, generator=gen)
        tensors[p + "self_attn.q_norm.weight"] = bf16(d, scale=0.05, generator=gen)
        tensors[p + "self_attn.k_norm.weight"] = bf16(d, scale=0.05, generator=gen)
        tensors[p + "self_attn.softmax_offset"] = bf16(heads, scale=0.05, generator=gen)
        if i < config["first_k_dense_replace"]:
            w = config["intermediate_size"]
            tensors[p + "mlp.gate_proj.weight"] = bf16(w, h, generator=gen)
            tensors[p + "mlp.up_proj.weight"] = bf16(w, h, generator=gen)
            tensors[p + "mlp.down_proj.weight"] = bf16(h, w, generator=gen)
        else:
            e = config["n_routed_experts"]
            w = config["moe_intermediate_size"]
            s = config["shared_expert_intermediate_size"]
            tensors[p + "moe.gate.weight"] = torch.randn(e, h, generator=gen, dtype=torch.float32)
            tensors[p + "moe.router_bias"] = torch.randn(e, generator=gen, dtype=torch.float32) * 0.1
            for proj, rows, cols in (("gate_proj", w, h), ("up_proj", w, h),
                                     ("down_proj", h, w)):
                codes, scales = mxp4_tensor(gen, e, rows, cols)
                tensors[p + f"moe.{proj}.weight"] = codes
                tensors[p + f"moe.{proj}.weight_scale"] = scales
            tensors[p + "share_expert.gate_proj.weight"] = bf16(s, h, generator=gen)
            tensors[p + "share_expert.up_proj.weight"] = bf16(s, h, generator=gen)
            tensors[p + "share_expert.down_proj.weight"] = bf16(h, s, generator=gen)
    save_file(tensors, str(out / "model.safetensors"))


if __name__ == "__main__":
    main()
