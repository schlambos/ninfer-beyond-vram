"""One-off patch: admit the Agnes 3.1 Flash names in tools/convert/qwen4_exp.py."""
from pathlib import Path

p = Path("tools/convert/qwen4_exp.py")
s = p.read_text()

old_arch = '''_EXP_ARCHITECTURES = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                      "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")
# The MoE text config's model types: Flash-Next's and the qwen4_moe alias.
_EXP_MODEL_TYPES = ("qwen4_exp_text", "qwen4_moe_text", "qwen4_moe")'''
new_arch = '''from .agnes_aliases import (AGNES_ARCHITECTURES, AGNES_MODEL_TYPES, normalize_layer_types)

_EXP_ARCHITECTURES = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                      "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                      *AGNES_ARCHITECTURES)
# The MoE text config's model types: Flash-Next's, the qwen4_moe alias and Agnes 3.1 Flash's.
_EXP_MODEL_TYPES = ("qwen4_exp_text", "qwen4_moe_text", "qwen4_moe", *AGNES_MODEL_TYPES)'''
assert s.count(old_arch) == 1, "architecture tuple"
s = s.replace(old_arch, new_arch)

old_layers = '''    elif isinstance(layers, list):
        # transformers names the sparse-attention blocks "indexed_attention" and saves that name.
        layers = ["full_attention" if k == "indexed_attention" else k for k in layers]'''
new_layers = '''    elif isinstance(layers, list):
        # transformers names the sparse-attention blocks "indexed_attention" and saves that name;
        # Agnes 3.1 Flash saves its own two names.
        layers = ["full_attention" if k == "indexed_attention" else k for k in layers]
        layers = normalize_layer_types(layers)'''
assert s.count(old_layers) == 1, "layer types"
s = s.replace(old_layers, new_layers)

old_mtp = '''    mtp = raw.get("mtp")
    if not isinstance(mtp, dict):
        raise ValueError("text.mtp must describe the MTP block")'''
new_mtp = '''    mtp = raw.get("mtp")
    if not isinstance(mtp, dict):
        raise ValueError("text.mtp must describe the MTP block")
    if isinstance(mtp.get("layer_types"), list):
        mtp = {**mtp, "layer_types": normalize_layer_types(mtp["layer_types"])}'''
assert s.count(old_mtp) == 1, "mtp"
s = s.replace(old_mtp, new_mtp)

p.write_text(s)
print("patched tools/convert/qwen4_exp.py for the Agnes aliases")
