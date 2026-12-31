"""Agnes 3.1 Flash aliases for the Qwen3.8-Flash-Next / Qwen4 adapter.

Agnes-AI/Agnes-3.1-Flash is Qwen4-35B-A3B mathematics with renamed identifiers: the model
type, the architecture class and the two layer-type names differ, and the checkpoint is
already expanded to 48 layers. Everything else in tools/convert/qwen4_exp.py applies
unchanged, so the release converts through the same adapter with these names admitted.
"""
from __future__ import annotations

AGNES_ARCHITECTURES = ("AgnesMoeForConditionalGeneration", "AgnesMoeForCausalLM")
AGNES_MODEL_TYPES = ("agnes_moe_text", "agnes_moe")

# The release's own names for the two mixer kinds, as vllm_plugin/agnes_moe_vllm_plugin
# maps them onto Qwen4Exp's.
AGNES_LAYER_TYPES = {
    "agnes_delta_attention": "linear_attention",
    "agnes_global_attention": "full_attention",
}


def normalize_layer_types(layers):
    """The layer-type names of a text or MTP config, in the adapter's own vocabulary."""
    if not isinstance(layers, list):
        return layers
    return [AGNES_LAYER_TYPES.get(kind, kind) for kind in layers]
