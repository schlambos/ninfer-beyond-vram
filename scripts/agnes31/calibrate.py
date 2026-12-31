"""Activation and routing sensitivity of Agnes 3.1 Flash, from a bounded BF16 reference pass.

    python scripts/agnes31/calibrate.py --out-stats stats.json --out-allocation allocation.json

The official BF16 checkpoint never fits on G7 at once, so the reference runs one decoder
layer at a time: the layer's tensors stream from the hub (tools/convert/sources/hf_remote),
the calibration batches' hyper-connection stacks run through the official layer code
(AgnesMoeTextDecoderLayer from the release's modeling_agnes_moe.py, in donors-agnes/agnes_ref),
and the layer is freed before the next loads. Routed experts occupy 1.5 GiB of BF16 a layer;
the whole pass peaks at one layer's weights plus the batches' stacks.

For every release layer 0..47 the pass records, over the calibration tokens:

* routing counts per expert and the top-k routing indices of every token (from the router's
  own top-8 indices), so the three visits of layers 16-19 can be compared token by token;
* the diagonal of the activation second-moment matrix at the gate_up input and at the down
  input of every expert, summed over the tokens the router sent there;
* the same diagonal for every trunk projection's input;
* the squared column norm of every trunk artifact and every expert projection, from the
  layer's BF16 weights while they are loaded (so the weights are read from the hub once).

Layers 20-27 repeat layers 16-19 bit for bit; the pass keeps layers 16-19's host state and
re-runs those weights for the three visits instead of fetching them again. The PLE n-gram
table is the local BF16 sidecar, read by row; the 40 GiB of shard tensors in the checkpoint
is never fetched.

An expert's sensitivity cost is sum_j H_j * ||W_:,j||^2 (the expected output error energy of
a relative weight error, OrbitQuant's GPTQ form), with the Hessian of rarely routed experts
shrunk toward their layer's mean, as orbitquant.gptq's shrink does. Layers 20-27 are the
second and third visits to layers 16-19, so their costs aggregate onto the stored layers.
orbitquant.calibration.bits.plan_bits then spends a mean width over the experts and the
trunk separately; the raw costs and sizes are saved so a plan can be recomputed without
rerunning the pass. The calibration corpus is local text (the NInfer documentation, tools
and qwen4_exp sources), disjoint from every evaluation prompt used on this machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "/home/matt/ninfer-lab/donors-agnes")

MODEL_DIR = Path("/home/matt/ninfer-lab/models/agnes31/src")
SIDECAR = "/home/matt/ninfer-lab/models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
REPO_ROOT = Path("/home/matt/ninfer-lab/src/agnes31-g7")
STORED = list(range(20)) + list(range(28, 48))
VISITS = {16: (16, 20, 24), 17: (17, 21, 25), 18: (18, 22, 26), 19: (19, 23, 27)}
SIDECAR_ROWS = 160_003_584
SIDECAR_WIDTH = 128

# Trunk artifacts and the checkpoint module each one comes from. A module whose checkpoint
# rows are split across several artifacts lists its split below.
TRUNK_MODULES = (
    ("linear_attn.in_proj_qkv", ("gdn/query", "gdn/key", "gdn/value")),
    ("linear_attn.in_proj_z", ("gdn/z",)),
    ("linear_attn.out_proj", ("gdn/output",)),
    ("self_attn.q_proj", ("attention/query", "attention/gate")),
    ("self_attn.k_proj", ("attention/key",)),
    ("self_attn.v_proj", ("attention/value",)),
    ("self_attn.o_proj", ("attention/output",)),
    ("self_attn.indexer.index_qk_proj", ("indexer/query", "indexer/key")),
    ("mlp.shared_expert.gate_proj", ("moe/shared/gate",)),
    ("mlp.shared_expert.up_proj", ("moe/shared/up",)),
    ("mlp.shared_expert.down_proj", ("moe/shared/down",)),
    ("ple.key_proj", ("ple/key",)),
    ("ple.value_proj", ("ple/value",)),
)


def corpus_tokens(tokenizer, max_tokens: int, seq_len: int) -> tuple[torch.Tensor, dict]:
    files = sorted(REPO_ROOT.glob("docs/**/*.md")) + sorted(REPO_ROOT.glob("tools/**/*.py"))
    files += sorted(REPO_ROOT.glob("src/models/qwen4_exp/*.cpp"))[:12]
    text = "\n\n".join(path.read_text(errors="ignore") for path in files)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    ids = ids[: (len(ids) // seq_len) * seq_len]
    tokens = torch.tensor(ids, dtype=torch.long).reshape(-1, seq_len)
    summary = {
        "files": len(files),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "characters": len(text),
        "vocabulary_token_count": len(tokenizer.encode(text, add_special_tokens=False).ids),
    }
    return tokens[: max_tokens // seq_len], summary


def heldout_tokens(tokenizer, count: int = 1024) -> tuple[list[int], str]:
    """A held-out fixed text for teacher-forced comparison with the BF16 reference: the first
    `count` tokens of the repository's README.md (not in the calibration file list), chosen so
    that decode -> encode round-trips to the identical token ids for the engine's prompt."""
    text = (REPO_ROOT / "README.md").read_text(errors="ignore")
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    for start in range(0, max(1, len(ids) - count + 1), 64):
        window = ids[start:start + count]
        if len(window) < count:
            break
        decoded = tokenizer.decode(window)
        if tokenizer.encode(decoded, add_special_tokens=False).ids == window:
            return window, decoded
    raise ValueError("README.md has no token window that round-trips through decode")


class SidecarRows(torch.nn.Module):
    """The PLE n-gram table's rows from the local BF16 sidecar, by global row index."""

    def __init__(self, path: str, rows: int, width: int):
        super().__init__()
        import numpy as np

        self._map = np.memmap(path, dtype=np.uint16, mode="r", offset=4096,
                              shape=(rows, width))
        self.weight = torch.empty(0)  # the caller reads .weight.device only

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = torch.from_numpy(self._map[ids.cpu().numpy().reshape(-1)].copy())
        return rows.view(torch.bfloat16).reshape(*ids.shape, -1)


def bounded_ngram_class(modeling):
    """The release's n-gram embedding without its 160M x 128 dense weight: the official class
    allocates an 82 GiB float32 nn.Embedding in __init__, so this subclass repeats the
    release's bookkeeping (modeling_agnes_moe.py AgnesMoeTextNGramEmbedding.__init__) and
    reads the rows from the local BF16 sidecar instead. forward() and
    _shift_right_ignore_eos() are the release's own."""
    base = modeling.AgnesMoeTextNGramEmbedding

    class SidecarNGramEmbedding(base):
        def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
            torch.nn.Module.__init__(self)
            self.layer_idx = layer_idx
            self.ngram_size = config.ngram_size
            self.context_len = self.ngram_size - 1
            self.heads_per_ngram = config.heads_per_ngram
            self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            self.ple_layer_index = ple_layer_index
            self.unigram_vocab_size = config.vocab_size
            self.ngram_vocab_size_base = config.ngram_vocab_size_base
            head_dim_per_ngram = embedding_dim // self.ngram_heads
            self.seed = config.seed
            self.eos_token_id = config.eos_token_id[0] if isinstance(
                config.eos_token_id, list) else config.eos_token_id
            head_vocab_sizes, head_offsets, total = [], [], 0
            for head_idx in range(self.ngram_heads):
                global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
                size = modeling._find_nth_prime_after(
                    self.ngram_vocab_size_base - 1, global_head_idx + 1)
                head_vocab_sizes.append(size)
                head_offsets.append(total)
                total += size
            self.head_vocab_sizes = head_vocab_sizes
            self.head_offsets = head_offsets
            self.total_vocab_size = total
            self.layer_multipliers = torch.nn.Buffer(modeling._build_layer_multipliers(
                self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed))
            self.ngram_heads_vocab_sizes = torch.nn.Buffer(
                torch.tensor(head_vocab_sizes, dtype=torch.long))
            self.ngram_heads_offsets = torch.nn.Buffer(
                torch.tensor(head_offsets, dtype=torch.long))
            if head_dim_per_ngram != SIDECAR_WIDTH:
                raise ValueError(f"ngram row width {head_dim_per_ngram} != sidecar {SIDECAR_WIDTH}")
            self.ngram_embedding = SidecarRows(SIDECAR, SIDECAR_ROWS, head_dim_per_ngram)

    return SidecarNGramEmbedding


class LayerStats:
    def __init__(self, experts: int):
        self.counts = torch.zeros(experts, dtype=torch.long)
        self.gate_h = torch.zeros(experts, 2048)
        self.down_h = torch.zeros(experts, 512)
        self.trunk_h: dict[str, torch.Tensor] = {}
        self.routes: list[torch.Tensor] = []
        self.tokens = 0


def expert_column_norms(weight: torch.Tensor) -> torch.Tensor:
    """Squared column norms of each expert's matrix: weight [experts, rows, columns] -> [experts, columns]."""
    out = torch.empty(weight.shape[0], weight.shape[2], dtype=torch.float32)
    for start in range(0, weight.shape[0], 8):
        block = weight[start:start + 8].float()
        out[start:start + block.shape[0]] = block.pow(2).sum(dim=1)
    return out


def role_column_norms(weight: torch.Tensor, suffix: str, artifacts: tuple[str, ...],
                      config) -> dict[str, tuple[torch.Tensor, int]]:
    """Squared column norms and element count of every artifact role a checkpoint module feeds."""
    w = weight
    cols = w.shape[1]
    if suffix == "linear_attn.in_proj_qkv":
        kg = config.linear_num_key_heads * config.linear_key_head_dim
        vg = config.linear_num_value_heads * config.linear_value_head_dim
        spans = {"gdn/query": (0, kg), "gdn/key": (kg, 2 * kg), "gdn/value": (2 * kg, 2 * kg + vg)}
        out = {}
        for name in artifacts:
            lo, hi = spans[name]
            block = w[lo:hi].float()
            out[name] = (block.pow(2).sum(0), (hi - lo) * cols)
        return out
    if suffix == "self_attn.q_proj":
        heads, d = config.num_attention_heads, config.head_dim
        view = w.view(heads, 2, d, cols)
        out = {}
        for name in artifacts:
            block = view[:, 1 if name.endswith("/gate") else 0].float()
            out[name] = (block.pow(2).sum(dim=(0, 1)), heads * d * cols)
        return out
    if suffix == "self_attn.indexer.index_qk_proj":
        q = config.indexer_n_heads * config.indexer_head_dim
        spans = {"indexer/query": (0, q), "indexer/key": (q, w.shape[0])}
        out = {}
        for name in artifacts:
            lo, hi = spans[name]
            block = w[lo:hi].float()
            out[name] = (block.pow(2).sum(0), (hi - lo) * cols)
        return out
    full = w.float().pow(2).sum(0)
    return {name: (full, w.shape[0] * cols) for name in artifacts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-stats", required=True)
    parser.add_argument("--out-allocation", required=True)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expert-mean-bits", type=float, default=3.5)
    parser.add_argument("--trunk-mean-bits", type=float, default=6.0)
    parser.add_argument("--expert-min-bits", type=float, default=2.0)
    parser.add_argument("--expert-max-bits", type=float, default=6.0)
    parser.add_argument("--shrink-tokens", type=int, default=256)
    parser.add_argument("--heldout-tokens", type=int, default=1024)
    args = parser.parse_args()

    import agnes_ref.modeling_agnes_moe as modeling
    from agnes_ref.configuration_agnes_moe import AgnesMoeConfig
    from agnes_ref.modeling_agnes_moe import (
        AgnesMoeTextDecoderLayer,
        AgnesMoeTextGatedResidual,
        AgnesMoeTextRotaryEmbedding,
    )
    from tokenizers import Tokenizer
    from tools.convert.sources.hf_remote import RemoteSafetensorsSource
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    # The PLE layer's n-gram table comes from the local sidecar, not the checkpoint's shards.
    modeling.AgnesMoeTextNGramEmbedding = bounded_ngram_class(modeling)

    device = torch.device(args.device)
    full = json.loads((MODEL_DIR / "config.json").read_text())
    config = AgnesMoeConfig(**full).text_config
    experts = config.num_experts

    store = RemoteSafetensorsSource(
        "Agnes-AI/Agnes-3.1-Flash", "1dee682a8f3fd044fe6fc58c4306cb39124db1e5",
        MODEL_DIR, cache_bytes=6 << 30)

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat" / "tokenizer.json"))
    tokens, corpus = corpus_tokens(tokenizer, args.tokens, args.seq_len)
    print(f"calibration: {tokens.numel()} tokens in {len(tokens)} sequences of "
          f"{args.seq_len}; corpus {corpus['files']} files sha256 {corpus['sha256'][:16]}",
          flush=True)
    batches = [tokens[i:i + args.batch].to(device) for i in range(0, len(tokens), args.batch)]
    heldout_ids, heldout_text = heldout_tokens(tokenizer, args.heldout_tokens)
    heldout_tensor = torch.tensor([heldout_ids], dtype=torch.long, device=device)
    print(f"held-out reference text: {len(heldout_ids)} tokens from README.md", flush=True)

    def load_tensor(name: str) -> torch.Tensor:
        info = store.describe(name)
        flat = store.read_flat(name)
        return flat.reshape(info.shape).clone()

    # Embedding and the rotary tables.
    embed = load_tensor("model.language_model.embed_tokens.weight").to(device)
    rotary = AgnesMoeTextRotaryEmbedding(config=config).to(device)
    eos_token_id = config.eos_token_id
    eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
    hiddens = []
    masks = None
    for ids in batches:
        embeds = F.embedding(ids, embed)
        if masks is None:
            mask_kwargs = {"config": config, "inputs_embeds": embeds,
                           "attention_mask": None, "cache": None}
            masks = (create_compression_mask(**mask_kwargs),
                     create_recurrent_attention_mask(**mask_kwargs))
        position_ids = torch.arange(ids.shape[1], device=device).view(1, 1, -1) \
            .expand(3, ids.shape[0], -1)
        hiddens.append((embeds.repeat(1, 1, config.hc_count),
                        rotary(embeds, position_ids)))
    # The held-out sequence carried through the same layers for the BF16 reference logits.
    heldout_embeds = F.embedding(heldout_tensor, embed)
    heldout_kwargs = {"config": config, "inputs_embeds": heldout_embeds,
                      "attention_mask": None, "cache": None}
    heldout_indexed = create_compression_mask(**heldout_kwargs)
    heldout_conv = create_recurrent_attention_mask(**heldout_kwargs)
    heldout_position_ids = torch.arange(heldout_tensor.shape[1], device=device) \
        .view(1, 1, -1).expand(3, heldout_tensor.shape[0], -1)
    heldout_hidden = heldout_embeds.repeat(1, 1, config.hc_count)
    heldout_rotary = rotary(heldout_embeds, heldout_position_ids)
    heldout_ple_ids = (heldout_tensor if heldout_conv is None else
                       torch.where(heldout_conv.bool(), heldout_tensor,
                                   torch.full_like(heldout_tensor, eos_token_id)))
    del heldout_embeds, heldout_kwargs
    del embed
    if device.type == "cuda":
        torch.cuda.empty_cache()
    indexed_mask, conv_mask = masks
    conv_mask_bool = conv_mask.bool() if conv_mask is not None else None

    prefix = "model.language_model.layers"
    stored_releases = set(STORED)
    stats: dict[int, LayerStats] = {}
    expert_norms: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    trunk_norms: dict[int, dict[str, tuple[torch.Tensor, int]]] = {}
    held_states: dict[int, dict[str, torch.Tensor]] = {}
    bytes_before = store.bytes_read

    for layer_idx in range(config.num_hidden_layers):
        if 20 <= layer_idx < 28:
            # Bit-identical repeat of layer 16..19: reuse that layer's loaded weights.
            source_idx = 16 + (layer_idx - 16) % 4
            state = held_states[source_idx]
        else:
            state = {}
            for name in store.weight_map:
                if not name.startswith(f"{prefix}.{layer_idx}."):
                    continue
                key = name.split(f"{prefix}.{layer_idx}.", 1)[1]
                if "ngram_embedding" in key:
                    continue  # the 40 GiB PLE table is read from the local sidecar
                state[key] = load_tensor(name)
            if layer_idx in stored_releases:
                expert_norms[layer_idx] = (
                    expert_column_norms(state["mlp.experts.gate_up_proj"]),
                    expert_column_norms(state["mlp.experts.down_proj"]),
                )
                trunk_norms[layer_idx] = {}
                for suffix, artifacts in TRUNK_MODULES:
                    key = suffix + ".weight"
                    if key not in state:
                        continue
                    trunk_norms[layer_idx][suffix] = role_column_norms(
                        state[key], suffix, artifacts, config)
            if 16 <= layer_idx < 20:
                held_states[layer_idx] = state
        layer = AgnesMoeTextDecoderLayer(config, layer_idx)
        missing, unexpected = layer.load_state_dict(state, strict=False)
        bad = [k for k in missing if "ngram_embedding" not in k]
        bad_unexpected = [k for k in unexpected if "ngram_embedding.shard" not in k]
        if bad or bad_unexpected:
            raise ValueError(f"layer {layer_idx}: missing {bad[:4]} unexpected "
                             f"{bad_unexpected[:4]}")
        if 20 <= layer_idx < 28:
            pass  # state belongs to held_states; do not drop it
        else:
            del state
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()

        collected = LayerStats(experts)
        handles = []

        def expert_hook(module, inputs, output, collected=collected):
            hidden, top_k_index, _ = inputs
            flat_index = top_k_index.reshape(-1)
            collected.routes.append(top_k_index.detach().to(torch.int16).cpu())
            collected.counts += torch.bincount(
                top_k_index.detach().reshape(-1).to(torch.int64).cpu(), minlength=experts)
            with torch.no_grad():
                for expert in torch.unique(flat_index).tolist():
                    rows = hidden[(top_k_index == expert).any(dim=1)]
                    collected.gate_h[expert] += rows.float().pow(2).sum(0).cpu()
                    gate, up = F.linear(rows, module.gate_up_proj[expert]).chunk(2, dim=-1)
                    middle = module.act_fn(gate) * up
                    collected.down_h[expert] += middle.float().pow(2).sum(0).cpu()

        handles.append(layer.mlp.experts.register_forward_hook(expert_hook))
        for name, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            suffix = next((s for s, _ in TRUNK_MODULES if name.endswith(s)), None)
            if suffix is None:
                continue

            def trunk_hook(module, inputs, output, suffix=suffix, collected=collected):
                x = inputs[0].reshape(-1, inputs[0].shape[-1])
                acc = collected.trunk_h.setdefault(suffix, torch.zeros(x.shape[-1]))
                acc += x.float().pow(2).sum(0).cpu()

            handles.append(module.register_forward_hook(trunk_hook))

        with torch.no_grad():
            for b, (hidden, position_embeddings) in enumerate(hiddens):
                ids = batches[b]
                ple_ids = (ids if conv_mask_bool is None else
                           torch.where(conv_mask_bool, ids,
                                       torch.full_like(ids, eos_token_id)))
                out = layer(hidden, position_embeddings=position_embeddings,
                            attention_mask=indexed_mask, conv_mask=conv_mask, cache=None,
                            ple_input_ids=ple_ids)
                hiddens[b] = (out, position_embeddings)
                collected.tokens += ids.numel()
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            heldout_hidden = layer(heldout_hidden,
                                   position_embeddings=heldout_rotary,
                                   attention_mask=heldout_indexed, conv_mask=heldout_conv,
                                   cache=None, ple_input_ids=heldout_ple_ids)
        stats[layer_idx] = collected
        print(f"layer {layer_idx}: routed {int(collected.counts.sum())} pairs, "
              f"{int((collected.counts > 0).sum())}/{experts} experts used, "
              f"min {int(collected.counts.min())} max {int(collected.counts.max())}",
              flush=True)
        del layer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del hiddens, batches, masks, conv_mask, conv_mask_bool
    del heldout_indexed, heldout_conv, heldout_ple_ids
    held_states.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # BF16 reference next-token log-probabilities of the held-out text: the release's final
    # hyper-connection mixer and output head over the BF16 hidden states the 48 layers produced.
    mixer = AgnesMoeTextGatedResidual(config, use_combine=False)
    mixer.load_state_dict({
        suffix: load_tensor("model.language_model.hyper_connection_mixer." + suffix)
        for suffix in ("hc_norm.weight", "input_mix_weight_down.weight",
                       "input_mix_weight_up.weight")
    })
    mixer = mixer.to(device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        heldout_final = mixer(heldout_hidden)
        head_weight = load_tensor("lm_head.weight").to(device=device, dtype=torch.float32)
        reference_logprob: list[float] = []
        reference_top1: list[int] = []
        reference_argmax: list[int] = []
        ids_cpu = torch.tensor(heldout_ids)
        total = heldout_tensor.shape[1]
        for start in range(0, total - 1, 64):
            end = min(start + 64, total - 1)
            h = heldout_final[0, start:end].float()
            logits = h @ head_weight.T
            logp = torch.log_softmax(logits, dim=-1)
            targets = ids_cpu[start + 1:end + 1].to(device)
            reference_logprob.extend(
                logp.gather(1, targets.unsqueeze(1)).squeeze(1).cpu().tolist())
            predicted = logp.argmax(dim=-1)
            reference_top1.extend((predicted == targets).to(torch.int8).cpu().tolist())
            reference_argmax.extend(predicted.cpu().tolist())
            del logits, logp, h
        del head_weight, heldout_final, mixer
    reference_nll = [-x for x in reference_logprob]
    reference_eval = {
        "source": "README.md (repository root, not in the calibration file list)",
        "tokens": len(heldout_ids),
        "scored_positions": len(reference_nll),
        "ids": heldout_ids,
        "text": heldout_text,
        "logprob": reference_logprob,
        "top1_pred": reference_argmax,
        "top1_correct": int(sum(reference_top1)),
        "mean_nll": sum(reference_nll) / len(reference_nll),
        "perplexity": float(torch.exp(torch.tensor(sum(reference_nll) / len(reference_nll)))),
        "precision": "BF16 weights and activations through the release's 48 layers; "
                     "FP32 final hyper-connection mixer input to the head projection "
                     "(lm_head cast to FP32), log_softmax in FP32",
    }
    print(f"BF16 reference on {len(reference_nll)} held-out positions: "
          f"mean NLL {reference_eval['mean_nll']:.4f}, perplexity "
          f"{reference_eval['perplexity']:.3f}, top1 "
          f"{reference_eval['top1_correct']}/{len(reference_nll)}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Inter-pass routing overlap of the three visits to layers 16-19: share of each token's
    # top-8 expert set that the next visit selects again.
    visit_overlap = {}
    for core in range(16, 20):
        passes = [torch.cat(stats[v].routes).long() for v in VISITS[core]]
        pairs = []
        for a, b in ((0, 1), (1, 2), (0, 2)):
            overlap = 0.0
            for row in range(passes[0].shape[0]):
                sa = set(passes[a][row].tolist())
                sb = set(passes[b][row].tolist())
                overlap += len(sa & sb)
            pairs.append(overlap / (passes[0].shape[0] * 8))
        visit_overlap[str(core)] = {
            "visits": list(VISITS[core]),
            "pass0_1": round(pairs[0], 4),
            "pass1_2": round(pairs[1], 4),
            "pass0_2": round(pairs[2], 4),
        }
    print("visit routing overlap:", json.dumps(visit_overlap), flush=True)

    raw = {
        "layers": {},
        "layer_counts": {},
        "tokens": int(tokens.numel()),
        "stored_layers": STORED,
        "visits": {str(k): list(v) for k, v in VISITS.items()},
        "visit_routing_overlap": visit_overlap,
        "corpus": corpus,
        "reference_eval": reference_eval,
        "shrink_tokens": args.shrink_tokens,
        "bytes_read_from_hub": store.bytes_read - bytes_before,
        "fetches_from_hub": store.fetches,
    }
    for layer_idx in range(48):
        counts = stats[layer_idx].counts
        raw["layer_counts"][str(layer_idx)] = {
            "counts": counts.tolist(),
            "routed_pairs": int(counts.sum()),
            "experts_used": int((counts > 0).sum()),
        }

    expert_cost: dict[str, float] = {}
    expert_size: dict[str, int] = {}
    trunk_cost: dict[str, float] = {}
    trunk_size: dict[str, int] = {}
    for stored_idx, release in enumerate(STORED):
        visits = VISITS.get(release, (release,))
        gate_col, down_col = expert_norms[release]
        layer_mean_source = [stats[v] for v in visits]
        total_visit_tokens = max(1, sum(int(s.counts.sum()) for s in layer_mean_source))
        for expert in range(experts):
            for bank, h_key, col in (("gate_up", "gate_h", gate_col),
                                     ("down", "down_h", down_col)):
                summed = sum(getattr(stats[v], h_key)[expert] for v in visits)
                mean = sum(getattr(stats[v], h_key).sum(0) for v in visits) / total_visit_tokens
                shrunk = summed + args.shrink_tokens * mean
                key = f"text/layers/{stored_idx}/moe/experts/{expert}/{bank}"
                expert_cost[key] = float((shrunk * col[expert]).sum())
                expert_size[key] = 1024 * 2048 if bank == "gate_up" else 2048 * 512
        raw["layers"][str(release)] = {
            "counts": stats[release].counts.tolist(),
            "tokens": stats[release].tokens,
            "visits": list(visits),
        }
        for suffix, artifacts in TRUNK_MODULES:
            if suffix not in stats[release].trunk_h:
                continue
            h = sum(stats[v].trunk_h[suffix] for v in visits if suffix in stats[v].trunk_h)
            for artifact_rel, (norms, size) in trunk_norms[release][suffix].items():
                name = f"text/layers/{stored_idx}/{artifact_rel}"
                trunk_cost[name] = float((h * norms).sum())
                trunk_size[name] = int(size)

    raw["expert_cost"] = expert_cost
    raw["expert_size"] = expert_size
    raw["trunk_cost"] = trunk_cost
    raw["trunk_size"] = trunk_size

    from orbitquant.calibration.bits import plan_bits
    from orbitquant.codebooks.stq import GAUSSIAN_NMSE

    expert_widths = tuple(
        w for w in sorted(GAUSSIAN_NMSE)
        if args.expert_min_bits <= w <= args.expert_max_bits)
    trunk_widths = tuple(w for w in sorted(GAUSSIAN_NMSE) if 4.0 <= w <= 7.5)
    expert_plan = plan_bits(expert_cost, expert_size, mean_bits=args.expert_mean_bits,
                            widths=expert_widths, error=GAUSSIAN_NMSE)
    trunk_plan = plan_bits(trunk_cost, trunk_size, mean_bits=args.trunk_mean_bits,
                           widths=trunk_widths, error=GAUSSIAN_NMSE)
    allocation = {**expert_plan, **trunk_plan}
    Path(args.out_stats).write_text(json.dumps(raw))
    Path(args.out_allocation).write_text(json.dumps(
        {k: float(v) for k, v in sorted(allocation.items())}, indent=1, sort_keys=True))
    from collections import Counter
    dist = Counter(float(v) for v in expert_plan.values())
    print(f"wrote {args.out_allocation}: {len(expert_plan)} expert banks, "
          f"{len(trunk_plan)} trunk matrices; expert width counts "
          f"{dict(sorted(dist.items()))}, mean expert bits "
          f"{sum(expert_size[k] * expert_plan[k] for k in expert_plan) / sum(expert_size.values()):.3f}",
          flush=True)


if __name__ == "__main__":
    main()
