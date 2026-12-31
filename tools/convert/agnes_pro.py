"""Agnes 3.1 Pro (Agnes-AI/Agnes-3.1-Pro): the checkpoint's config and names normalized to the
Qwen3.8-Flash-Next mathematics the engine and the converter already implement.

The checkpoint's tensor names are Qwen4-Exp's (`model.language_model.layers.N.linear_attn.*`,
`self_attn.q_proj` with its interleaved gate, `mlp.experts.gate_up_proj`, the hyper-connection
mixers, the QSA indexer and the PLE), so only the config is normalized here:

  * architectures / model types -> the Qwen4-Exp names `qwen4_exp.text_config` accepts,
  * `agnes_delta_attention` / `agnes_global_attention` -> `linear_attention` / `full_attention`,
  * the MTP block the config declares is dropped: the checkpoint stores no MTP weights,
  * YaRN's factor and original window are carried into the artifact's `rope_parameters`, which
    `src/models/qwen4_exp/config.cpp` reads for the rotation past the native window.

Everything else (text config, n-gram component, logical parameters, recipes) is
`tools/convert/qwen4_exp.py`'s, unchanged.
"""

from __future__ import annotations

ARCHITECTURES = ("AgnesProForConditionalGeneration",)
MODEL_TYPE = "agnes_pro"
TEXT_MODEL_TYPE = "agnes_pro_text"

_LAYER_TYPES = {
    "agnes_delta_attention": "linear_attention",
    "agnes_global_attention": "full_attention",
}


def normalize_config(source: dict) -> dict:
    """The Agnes config.json as the Qwen4-Exp config the converter adapter reads."""
    architectures = source.get("architectures")
    if architectures != list(ARCHITECTURES):
        raise ValueError(f"unsupported Agnes architecture {architectures!r}")
    if source.get("model_type") != MODEL_TYPE:
        raise ValueError(f"expected model_type {MODEL_TYPE!r}, got {source.get('model_type')!r}")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("Agnes 3.1 Pro needs a text_config")
    text = dict(raw)
    if text.get("model_type") != TEXT_MODEL_TYPE:
        raise ValueError(f"expected text model_type {TEXT_MODEL_TYPE!r}")
    text["model_type"] = "qwen4_exp_text"
    layers = text.get("layer_types")
    if not isinstance(layers, list) or any(kind not in _LAYER_TYPES for kind in layers):
        raise ValueError("text.layer_types must name Agnes attention kinds")
    text["layer_types"] = [_LAYER_TYPES[kind] for kind in layers]
    rope = dict(text.get("rope_parameters") or {})
    if rope.get("rope_type") != "yarn":
        raise ValueError("Agnes 3.1 Pro rotates with YaRN")
    # The converter reads theta, partial rotation and the MRoPE sections; YaRN's factor and window
    # travel beside them (with_yarn) instead of as a rope type the adapter does not take.
    rope["rope_type"] = "default"
    rope.pop("factor", None)
    rope.pop("original_max_position_embeddings", None)
    text["rope_parameters"] = rope
    # The MTP block is declared but absent from the checkpoint: no MTP component is converted.
    for key in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings",
                "mtp_use_hidden_state_from_layer"):
        text.pop(key, None)
    normalized = dict(source)
    normalized["architectures"] = ["Qwen4ExpForCausalLM"]
    normalized["text_config"] = text
    return normalized


def yarn_parameters(source: dict) -> dict:
    """What the artifact's text config records of the checkpoint's YaRN rotation."""
    rope = (source.get("text_config") or {}).get("rope_parameters") or {}
    return {
        "yarn_factor": float(rope["factor"]),
        "original_max_position_embeddings": int(rope["original_max_position_embeddings"]),
    }


def with_yarn(text_config: dict, source: dict) -> dict:
    """The normalized text config as the artifact records it: the Agnes architecture name and the
    checkpoint's YaRN window and factor beside the rotation parameters."""
    rope = dict(text_config["rope_parameters"])
    rope.update(yarn_parameters(source))
    text_config = dict(text_config)
    text_config["architectures"] = ["AgnesProForCausalLM"]
    text_config["model_type"] = "agnes_pro_text"
    text_config["rope_parameters"] = rope
    return text_config


def build_model(base, *, components=("text",), layers=None, resource_overrides=None):
    """The Pro checkpoint's selected components, as `qwen4_exp.build_model` builds them, with the
    YaRN window recorded in the text component's config."""
    from . import qwen4_exp

    model = qwen4_exp.build_model(base, components=components, layers=layers,
                                  resource_overrides=resource_overrides)
    if "text" in model.components:
        model.components["text"]["config"] = with_yarn(model.components["text"]["config"],
                                                       base.raw_config)
    return model


# --- the n-gram rows ----------------------------------------------------------------------------

def ngram_rows(tokens, constants, eos: int, vocab_size: int) -> list[list[int]]:
    """The table rows the hash addresses for `tokens` (one row per head, token-major), exactly as
    src/models/qwen4_exp/ngram_hash.cpp and the reference's AgnesProTextNGramEmbedding compute
    them. `constants` is the `ngram` component's config."""
    order = constants["ngram_size"]
    heads_per_order = constants["heads_per_ngram"]
    heads = (order - 1) * heads_per_order
    multipliers, head_vocab, head_offset = (constants["multipliers"], constants["head_vocab"],
                                            constants["head_offset"])
    previous = [eos] * (order - 1)
    rows = []
    for token in tokens:
        if not 0 <= token < vocab_size:
            raise ValueError(f"token {token} outside the vocabulary")
        window = [token]
        cut = False
        for shift in range(1, order):
            value = previous[shift - 1]
            window.append(eos if cut else value)
            cut = cut or value == eos
        mixed = window[0] * multipliers[0]
        row = [0] * heads
        for ngram in range(2, order + 1):
            mixed ^= window[ngram - 1] * multipliers[ngram - 1]
            for slot in range(heads_per_order):
                head = (ngram - 2) * heads_per_order + slot
                row[head] = mixed % head_vocab[head] + head_offset[head]
        rows.append(row)
        previous = [token] + previous[:-1]
    return rows
