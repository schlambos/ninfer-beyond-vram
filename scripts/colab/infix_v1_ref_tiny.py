"""Run the model's own HF reference implementation (eager attention) on the synthetic checkpoint and
compare its last-token logits with the logits written by ninfer-infix."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

FP4_VALUES = np.array([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def dequant_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    # codes [..., cols/2], scales [..., cols/32]; adjacent pairs, low nibble first.
    e, rows, half = codes.shape
    cols = half * 2
    b = codes.reshape(e, rows, cols // 32, 16)
    lo = FP4_VALUES[b & 0x0F]
    hi = FP4_VALUES[b >> 4]
    pairs = np.stack([lo, hi], axis=-1).reshape(e, rows, cols // 32, 32)
    scale = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127)[..., None]
    return (pairs * scale).reshape(e, rows, cols).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--prompt-ids", required=True)
    ap.add_argument("--logits", type=Path, required=True)
    args = ap.parse_args()
    import importlib
    args.ref_dir.mkdir(parents=True, exist_ok=True)
    (args.ref_dir / "__init__.py").touch(exist_ok=True)
    sys.path.insert(0, str(args.ref_dir.parent))
    module = importlib.import_module(f"{args.ref_dir.name}.modeling_infix_v1")
    InfixV1ForCausalLM = module.InfixV1ForCausalLM
    InfixV1Config = importlib.import_module(
        f"{args.ref_dir.name}.configuration_infix_v1").InfixV1Config

    config_dict = json.loads((args.hf_dir / "config.json").read_text())
    config_dict.pop("quantization_config", None)
    config_dict.pop("auto_map", None)
    config_dict.pop("transformers_version", None)
    config = InfixV1Config(**config_dict)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = InfixV1ForCausalLM(config)
    model = model.to(device="cuda", dtype=torch.bfloat16)
    state = load_file(str(args.hf_dir / "model.safetensors"))
    new_state = {}
    consumed = set()
    for key in list(state):
        if key.endswith(".weight_scale"):
            continue
        if key.endswith(".weight"):
            scale_key = key[:-len(".weight")] + ".weight_scale"
            if scale_key in state:
                codes = state[key].numpy()
                scales = state[scale_key].numpy()
                deq = dequant_mxfp4(codes, scales)
                new_state[key] = torch.from_numpy(deq).to(torch.bfloat16)
                consumed.add(scale_key)
                consumed.add(key)
                continue
        new_state[key] = state[key]
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print("missing", missing)
    print("unexpected", unexpected)
    model.eval()
    ids = [int(x) for x in args.prompt_ids.replace(",", " ").split()]
    for name, param in model.named_parameters():
        if name.endswith("moe.gate.weight") or name.endswith("moa.gate.weight") or \
                name.endswith("moe.router_bias"):
            param.data = param.data.float()
        if name.endswith("moe.gate_proj.weight") or name.endswith("moe.up_proj.weight") or \
                name.endswith("moe.down_proj.weight"):
            pass
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    ref = out.logits[0, -1].float().cpu().numpy()
    got = np.fromfile(args.logits, dtype=np.float32)
    print("vocab", ref.shape[0], got.shape[0])
    diff = np.abs(ref - got)
    print("max_abs_diff", float(diff.max()), "mean_abs_diff", float(diff.mean()),
          "rms_diff", float(np.sqrt((diff ** 2).mean())))
    print("ref_top10", np.argsort(-ref)[:10].tolist())
    print("got_top10", np.argsort(-got)[:10].tolist())
    print("ref_top10_vals", np.sort(ref)[-10:].tolist())


if __name__ == "__main__":
    main()
