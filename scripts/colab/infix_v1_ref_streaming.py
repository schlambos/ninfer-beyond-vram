"""Full-model reference logits for a short prompt, layer-streamed on one GPU from the HF shards.

Runs the release's own modeling_infix_v1.py attention, RMSNorm and dense/shared MLP code with eager
attention, and evaluates its MoE mathematics (FP32 F.linear over the dequantized MXFP4 expert
weights) one expert at a time so a 121 GB checkpoint fits a 16 GB GPU. Writes float32 logits of the
prompt's last token for comparison with ninfer-infix --logits-file.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FP4_VALUES = np.array([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("/content/ninfer"))
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--prompt-ids", required=True)
    ap.add_argument("--logits-out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=0, help="debug: stop after N layers")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo_root))
    from tools.convert.sources.safetensors import SafetensorsSource

    hf_dir = args.hf_dir
    sys.path.insert(0, str(hf_dir.parent))
    (hf_dir / "__init__.py").touch(exist_ok=True)
    pkg = hf_dir.name
    config_mod = importlib.import_module(f"{pkg}.configuration_infix_v1")
    model_mod = importlib.import_module(f"{pkg}.modeling_infix_v1")
    from transformers.cache_utils import DynamicCache

    config_dict = json.loads((hf_dir / "config.json").read_text())
    for key in ("quantization_config", "auto_map", "transformers_version", "torch_dtype"):
        config_dict.pop(key, None)
    config = config_mod.InfixV1Config(**config_dict)
    config._attn_implementation = "eager"

    store = SafetensorsSource(hf_dir)
    dev = torch.device("cuda")
    ids = [int(x) for x in args.prompt_ids.replace(",", " ").split()]
    T = len(ids)

    def read(name, shape, dtype=torch.bfloat16):
        info = store.describe(name)
        if tuple(info.shape) != tuple(shape):
            raise ValueError(f"{name}: {info.shape} != {shape}")
        t = store.read_flat(name)
        return t.reshape(shape).to(dtype=dtype).to(dev)

    def read_float(name, shape):
        # F32 tensors stored as F32, BF16 vectors widened exactly.
        info = store.describe(name)
        t = store.read_flat(name)
        return t.reshape(shape).to(torch.float32).to(dev)

    # Embedding rows only.
    H = config.hidden_size
    emb = torch.empty((1, T, H), dtype=torch.bfloat16, device=dev)
    for i, token in enumerate(ids):
        row = store.read_flat("model.embed_tokens.weight", token * H, (token + 1) * H)
        emb[0, i] = row.to(torch.bfloat16).to(dev)
    x = emb

    # Router / expert helpers.
    lut = torch.tensor(FP4_VALUES, device=dev, dtype=torch.float32)

    def dequant_expert(prefix, expert, rows, cols):
        codes = store.read_flat(f"{prefix}.weight", expert * rows * (cols // 2),
                                (expert + 1) * rows * (cols // 2)).numpy().reshape(rows, cols // 2)
        scales = store.read_flat(f"{prefix}.weight_scale", expert * rows * (cols // 32),
                                 (expert + 1) * rows * (cols // 32)).numpy().reshape(
                                     rows, cols // 32)
        codes = torch.from_numpy(codes.copy()).to(dev)
        scales = torch.from_numpy(scales.copy()).to(dev)
        b = codes.reshape(rows, cols // 32, 16)
        lo = lut[(b & 0x0F).long()]
        hi = lut[(b >> 4).long()]
        pairs = torch.stack([lo, hi], dim=-1).reshape(rows, cols // 32, 32)
        scale = torch.pow(2.0, scales.float() - 127.0)
        return (pairs * scale[..., None]).reshape(rows, cols)

    def moe_forward(hidden, layer):
        # hidden [1,T,H] BF16
        prefix = f"model.layers.{layer}."
        E, top_k = config.n_routed_experts, config.num_experts_per_tok
        W, limit = config.moe_intermediate_size, float(config.swiglu_limits[layer])
        router = read_float(prefix + "moe.gate.weight", (E, H))
        bias = read_float(prefix + "moe.router_bias", (E,))
        x2d = hidden.reshape(-1, H)
        logits = x2d.to(torch.float32) @ router.t().to(torch.float32)
        gate_prob = torch.sigmoid(logits.float())
        _, indices = torch.topk(gate_prob + bias.unsqueeze(0), k=top_k, dim=1)
        topk_prob = torch.gather(gate_prob, 1, indices)
        topk_prob = topk_prob / (topk_prob.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_prob * float(config.routed_scaling_factor)
        out = torch.zeros_like(x2d)
        for e in range(E):
            token_idx, slot_idx = torch.where(indices == e)
            if token_idx.numel() == 0:
                continue
            cur = x2d[token_idx].float()
            gate_w = dequant_expert(prefix + "moe.gate_proj", e, W, H)
            up_w = dequant_expert(prefix + "moe.up_proj", e, W, H)
            gate = cur @ gate_w.t()
            up = cur @ up_w.t()
            if limit > 0:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            mid = F.silu(gate) * up
            del gate_w, up_w, gate, up
            down_w = dequant_expert(prefix + "moe.down_proj", e, H, W)
            expert_out = mid @ down_w.t()
            del down_w, mid
            expert_out = expert_out * topk_weights[token_idx, slot_idx, None]
            out.index_add_(0, token_idx, expert_out.to(x2d.dtype))
            del expert_out, cur
        return out.reshape(1, T, H)

    def load_module(module, prefix, names):
        with torch.no_grad():
            params = dict(module.named_parameters())
            for local, source in names.items():
                info = store.describe(prefix + source)
                t = store.read_flat(prefix + source).reshape(info.shape)
                target = params[local]
                if target.dtype != t.dtype:
                    t = t.to(target.dtype)
                target.copy_(t.to(target.device))

    def layer_forward(x_in, i):
        prefix = f"model.layers.{i}."
        sliding = config.layer_types[i] == "sliding_attention"
        norm_in = model_mod.InfixV1RMSNorm(H, eps=config.rms_norm_eps).to(dev, torch.bfloat16)
        norm_ffn = model_mod.InfixV1RMSNorm(H, eps=config.rms_norm_eps).to(dev, torch.bfloat16)
        load_module(norm_in, prefix, {"weight": "input_layernorm.weight"})
        load_module(norm_ffn, prefix, {"weight": "post_attention_layernorm.weight"})
        attn = model_mod.InfixV1Attention(config, i).to(dev, torch.bfloat16)
        # Keep the rotary inv_freq table in FP32, as the release's rope_fp32 intends.
        attn.rotary_emb.inv_freq = attn.rotary_emb.inv_freq.float()
        load_module(attn, prefix, {
            "q_proj.weight": "self_attn.q_proj.weight",
            "k_proj.weight": "self_attn.k_proj.weight",
            "v_proj.weight": "self_attn.v_proj.weight",
            "o_proj.weight": "self_attn.o_proj.weight",
            "q_norm.weight": "self_attn.q_norm.weight",
            "k_norm.weight": "self_attn.k_norm.weight",
            "softmax_offset": "self_attn.softmax_offset",
        })
        q_idx = torch.arange(T, device=dev).view(T, 1)
        k_idx = torch.arange(T, device=dev).view(1, T)
        mask = k_idx <= q_idx
        if sliding:
            mask = mask & (k_idx > q_idx - config.sliding_window)
        mask = mask.view(1, 1, T, T)
        pos = torch.arange(T, device=dev).view(1, T)
        cache_pos = torch.arange(T, device=dev)
        residual = x_in
        h = norm_in(x_in)
        attn_out, _ = attn(h, mask, pos, None, cache_pos)
        x_out = residual + attn_out
        residual = x_out
        h = norm_ffn(x_out)
        if i < config.first_k_dense_replace:
            mlp = model_mod.InfixV1MLP(H, config.intermediate_size,
                                       limit=float(config.swiglu_limits_shared[i])).to(
                                           dev, torch.bfloat16)
            load_module(mlp, prefix, {
                "gate_proj.weight": "mlp.gate_proj.weight",
                "up_proj.weight": "mlp.up_proj.weight",
                "down_proj.weight": "mlp.down_proj.weight",
            })
            h_out = mlp(h)
        else:
            shared = model_mod.InfixV1MLP(H, config.shared_expert_intermediate_size,
                                          limit=float(config.swiglu_limits_shared[i])).to(
                                              dev, torch.bfloat16)
            load_module(shared, prefix, {
                "gate_proj.weight": "share_expert.gate_proj.weight",
                "up_proj.weight": "share_expert.up_proj.weight",
                "down_proj.weight": "share_expert.down_proj.weight",
            })
            h_out = moe_forward(h, i) + shared(h)
        return residual + h_out

    with torch.no_grad():
        layers = args.layers or config.num_hidden_layers
        for i in range(layers):
            x = layer_forward(x, i)
            print(f"layer {i} done", flush=True)
        final_norm = model_mod.InfixV1RMSNorm(H, eps=config.rms_norm_eps).to(dev, torch.bfloat16)
        load_module(final_norm, "", {"weight": "model.norm.weight"})
        x = final_norm(x)
        head = store.read_flat("lm_head.weight").reshape(config.vocab_size, H).to(
            dtype=torch.bfloat16).to(dev)
        logits = F.linear(x, head)[0, -1].float().cpu().numpy()
        logits.astype(np.float32).tofile(args.logits_out)
        print("wrote", args.logits_out, "top10", np.argsort(-logits)[:10].tolist())


if __name__ == "__main__":
    main()
