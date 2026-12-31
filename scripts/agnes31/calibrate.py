"""Activation and routing sensitivity of Agnes 3.1 Flash, from a bounded BF16 reference pass.

    python scripts/agnes31/calibrate.py --out-stats stats.json --out-allocation allocation.json

The official BF16 checkpoint never fits on G7 at once, so the reference runs one decoder
layer at a time: the layer's tensors stream from the hub (tools/convert/sources/hf_remote),
the calibration batches' hyper-connection stacks run through the official layer code
(AgnesMoeTextDecoderLayer from the release's modeling_agnes_moe.py, in donors-agnes/agnes_ref),
and the layer is freed before the next loads. Routed experts occupy 1.5 GiB of BF16 a layer;
the whole pass peaks at one layer's weights plus the batches' stacks.

For every layer the pass records, over the calibration tokens:

* routing counts per expert (from the router's own top-8 indices);
* the diagonal of the activation second-moment matrix at the gate_up input and at the down
  input of every expert, summed over the tokens the router sent there;
* the same diagonal for every trunk projection's input.

An expert's sensitivity cost is sum_j H_j * ||W_:,j||^2 (the expected output error energy of
a relative weight error, OrbitQuant's GPTQ form), with the Hessian of rarely routed experts
shrunk toward their layer's mean, as orbitquant.gptq's shrink does. Layers 20-27 are the
second and third visits to layers 16-19, so their costs aggregate onto the stored layers.
orbitquant.calibration.bits.plan_bits then spends a mean width over the experts and the
trunk separately. The calibration corpus is local text (the NInfer documentation and
sources), disjoint from every evaluation prompt used on this machine.
"""
from __future__ import annotations

import argparse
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

# Trunk projections by module suffix, and the artifact parameters each one feeds.
TRUNK = {
    "linear_attn.in_proj_qkv": ("gdn/query", "gdn/key", "gdn/value"),
    "linear_attn.in_proj_z": ("gdn/z",),
    "linear_attn.out_proj": ("gdn/output",),
    "self_attn.q_proj": ("attention/query", "attention/gate"),
    "self_attn.k_proj": ("attention/key",),
    "self_attn.v_proj": ("attention/value",),
    "self_attn.o_proj": ("attention/output",),
    "self_attn.indexer.index_qk_proj": ("indexer/query", "indexer/key"),
    "mlp.shared_expert.gate_proj": ("moe/shared/gate",),
    "mlp.shared_expert.up_proj": ("moe/shared/up",),
    "mlp.shared_expert.down_proj": ("moe/shared/down",),
    "ple.key_proj": ("ple/key",),
    "ple.value_proj": ("ple/value",),
}
SKIP_HOOK = ("in_proj_a", "in_proj_b", "hyper_connection", "rotary")


def corpus_tokens(max_tokens: int, seq_len: int) -> torch.Tensor:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat" / "tokenizer.json"))
    files = sorted(REPO_ROOT.glob("docs/**/*.md")) + sorted(REPO_ROOT.glob("tools/**/*.py"))
    files += sorted(REPO_ROOT.glob("src/models/qwen4_exp/*.cpp"))[:12]
    text = "\n\n".join(path.read_text(errors="ignore") for path in files)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    ids = ids[: (len(ids) // seq_len) * seq_len]
    tokens = torch.tensor(ids, dtype=torch.long).reshape(-1, seq_len)
    return tokens[: max_tokens // seq_len]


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


class LayerStats:
    def __init__(self, experts: int):
        self.counts = torch.zeros(experts, dtype=torch.long)
        self.gate_h = torch.zeros(experts, 2048)
        self.down_h = torch.zeros(experts, 512)
        self.trunk_h: dict[str, torch.Tensor] = {}
        self.tokens = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-stats", required=True)
    parser.add_argument("--out-allocation", required=True)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expert-mean-bits", type=float, default=3.0)
    parser.add_argument("--trunk-mean-bits", type=float, default=6.0)
    parser.add_argument("--shrink-tokens", type=int, default=512)
    args = parser.parse_args()

    from agnes_ref.configuration_agnes_moe import AgnesMoeConfig
    from agnes_ref.modeling_agnes_moe import (
        AgnesMoeTextDecoderLayer,
        AgnesMoeTextRotaryEmbedding,
    )
    from tools.convert.sources.hf_remote import RemoteSafetensorsSource
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    device = torch.device(args.device)
    full = json.loads((MODEL_DIR / "config.json").read_text())
    config = AgnesMoeConfig(**full).text_config
    experts = config.num_experts

    store = RemoteSafetensorsSource(
        "Agnes-AI/Agnes-3.1-Flash", "1dee682a8f3fd044fe6fc58c4306cb39124db1e5",
        MODEL_DIR, cache_bytes=6 << 30)

    tokens = corpus_tokens(args.tokens, args.seq_len)
    print(f"calibration: {tokens.numel()} tokens in {len(tokens)} sequences of "
          f"{args.seq_len}", flush=True)
    batches = [tokens[i:i + args.batch].to(device) for i in range(0, len(tokens), args.batch)]

    def load_tensor(name: str) -> torch.Tensor:
        info = store.describe(name)
        flat = store.read_flat(name)
        return flat.reshape(info.shape).clone()

    # Embedding and the rotary tables.
    embed = load_tensor("model.language_model.embed_tokens.weight").to(device)
    rotary = AgnesMoeTextRotaryEmbedding(config=config).to(device)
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
    del embed
    if device.type == "cuda":
        torch.cuda.empty_cache()
    indexed_mask, conv_mask = masks

    stats: dict[int, LayerStats] = {}
    prefix = "model.language_model.layers"
    for layer_idx in range(config.num_hidden_layers):
        layer = AgnesMoeTextDecoderLayer(config, layer_idx)
        state = {}
        for name, file in store.weight_map.items():
            if name.startswith(f"{prefix}.{layer_idx}."):
                state[name.split(f"{prefix}.{layer_idx}.", 1)[1]] = load_tensor(name)
        missing, unexpected = layer.load_state_dict(state, strict=False)
        bad = [k for k in missing if "ngram_embedding" not in k]
        bad_unexpected = [k for k in unexpected if "ngram_embedding.shard" not in k]
        if bad or bad_unexpected:
            raise ValueError(f"layer {layer_idx}: missing {bad[:4]} unexpected "
                             f"{bad_unexpected[:4]}")
        del state
        if layer.ple is not None:
            # Rows come from the local BF16 sidecar instead of the checkpoint's shards.
            layer.ple.ple_embedding.ngram_embedding = SidecarRows(SIDECAR, 160_003_584, 128)
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()

        collected = LayerStats(experts)
        handles = []

        def expert_hook(module, inputs, output, collected=collected):
            hidden, top_k_index, _ = inputs
            flat_index = top_k_index.reshape(-1)
            collected.counts += torch.bincount(flat_index, minlength=experts).cpu()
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
            if any(skip in name for skip in SKIP_HOOK):
                continue
            if not any(name.endswith(suffix) or suffix in name for suffix in TRUNK):
                continue

            def trunk_hook(module, inputs, output, name=name, collected=collected):
                x = inputs[0].reshape(-1, inputs[0].shape[-1])
                acc = collected.trunk_h.setdefault(name, torch.zeros(x.shape[-1]))
                acc += x.float().pow(2).sum(0).cpu()

            handles.append(module.register_forward_hook(trunk_hook))

        with torch.no_grad():
            for b, (hidden, position_embeddings) in enumerate(hiddens):
                ids = batches[b]
                out = layer(hidden, position_embeddings=position_embeddings,
                            attention_mask=indexed_mask, conv_mask=conv_mask, cache=None,
                            ple_input_ids=ids)
                hiddens[b] = (out, position_embeddings)
                collected.tokens += ids.numel()
        for handle in handles:
            handle.remove()
        stats[layer_idx] = collected
        print(f"layer {layer_idx}: routed {int(collected.counts.sum())} pairs, "
              f"{int((collected.counts > 0).sum())}/{experts} experts used", flush=True)
        del layer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Column norms of the stored weights, from the checkpoint itself.
    def column_norms(name: str) -> torch.Tensor:
        return load_tensor(name).float().pow(2).sum(0).cpu()

    raw = {"layers": {}, "tokens": int(tokens.numel()), "stored_layers": STORED}
    expert_cost: dict[str, float] = {}
    expert_size: dict[str, int] = {}
    trunk_cost: dict[str, float] = {}
    trunk_size: dict[str, int] = {}
    for stored_idx, release in enumerate(STORED):
        visits = VISITS.get(release, (release,))
        gate_w = load_tensor(f"{prefix}.{release}.mlp.experts.gate_up_proj")
        down_w = load_tensor(f"{prefix}.{release}.mlp.experts.down_proj")
        gate_col = gate_w.float().pow(2).sum(1)  # [experts, in]
        down_col = down_w.float().pow(2).sum(1)
        del gate_w, down_w
        for expert in range(experts):
            for bank, h_key, col in (("gate_up", "gate_h", gate_col),
                                     ("down", "down_h", down_col)):
                summed = sum(getattr(stats[v], h_key)[expert] for v in visits)
                total_tokens = sum(int(stats[v].counts[expert]) for v in visits)
                mean = sum(getattr(stats[v], h_key).sum(0) for v in visits) / \
                    max(1, sum(int(stats[v].counts.sum()) for v in visits))
                shrunk = summed + args.shrink_tokens * mean
                key = f"text/layers/{stored_idx}/moe/experts/{expert}/{bank}"
                expert_cost[key] = float((shrunk * col[expert]).sum())
                expert_size[key] = int(col.shape[1] * (1024 if bank == "gate_up" else 2048))
        raw["layers"][str(release)] = {
            "counts": stats[release].counts.tolist(),
            "tokens": stats[release].tokens,
        }
        for suffix, artifact_names in TRUNK.items():
            module = next((n for n in stats[release].trunk_h if suffix in n), None)
            if module is None:
                continue
            h = sum(stats[v].trunk_h[module] for v in visits
                    if module in stats[v].trunk_h)
            # The module's weight in the checkpoint, for its column norms.
            weight_name = {
                "linear_attn.in_proj_qkv": f"{prefix}.{release}.linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z": f"{prefix}.{release}.linear_attn.in_proj_z.weight",
                "linear_attn.out_proj": f"{prefix}.{release}.linear_attn.out_proj.weight",
                "self_attn.q_proj": f"{prefix}.{release}.self_attn.q_proj.weight",
                "self_attn.k_proj": f"{prefix}.{release}.self_attn.k_proj.weight",
                "self_attn.v_proj": f"{prefix}.{release}.self_attn.v_proj.weight",
                "self_attn.o_proj": f"{prefix}.{release}.self_attn.o_proj.weight",
                "self_attn.indexer.index_qk_proj":
                    f"{prefix}.{release}.self_attn.indexer.index_qk_proj.weight",
                "mlp.shared_expert.gate_proj":
                    f"{prefix}.{release}.mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj":
                    f"{prefix}.{release}.mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj":
                    f"{prefix}.{release}.mlp.shared_expert.down_proj.weight",
                "ple.key_proj": f"{prefix}.{release}.ple.key_proj.weight",
                "ple.value_proj": f"{prefix}.{release}.ple.value_proj.weight",
            }[suffix]
            weight = load_tensor(weight_name)
            cost = float((h * weight.float().pow(2).sum(0).cpu()).sum())
            for artifact in artifact_names:
                key = f"text/layers/{stored_idx}/{artifact}"
                trunk_cost[key] = cost
                trunk_size[key] = int(weight.numel())
            del weight

    from orbitquant.calibration.bits import plan_bits
    from orbitquant.codebooks.stq import GAUSSIAN_NMSE

    widths = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    error = {w: GAUSSIAN_NMSE[w] for w in widths if w in GAUSSIAN_NMSE}
    if len(error) != len(widths):
        measured = {2.0: 0.2623, 2.5: 0.1873, 3.0: 0.1325, 3.5: 0.0945, 4.0: 0.0673,
                    4.5: 0.0482, 5.0: 0.0344}
        error = {w: measured[w] ** 2 for w in widths}
    expert_plan = plan_bits(expert_cost, expert_size, mean_bits=args.expert_mean_bits,
                            widths=widths, error=error)
    trunk_widths = (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5)
    trunk_error = {w: GAUSSIAN_NMSE[w] for w in trunk_widths if w in GAUSSIAN_NMSE}
    if len(trunk_error) != len(trunk_widths):
        trunk_error = None
    trunk_plan = plan_bits(trunk_cost, trunk_size, mean_bits=args.trunk_mean_bits,
                           widths=trunk_widths, error=trunk_error) \
        if trunk_error else {name: args.trunk_mean_bits for name in trunk_cost}

    allocation = {**expert_plan, **trunk_plan}
    Path(args.out_stats).write_text(json.dumps(raw, indent=1))
    Path(args.out_allocation).write_text(json.dumps(
        {k: float(v) for k, v in sorted(allocation.items())}, indent=1, sort_keys=True))
    print(f"wrote {args.out_allocation}: {len(expert_plan)} expert banks, "
          f"{len(trunk_plan)} trunk matrices", flush=True)


if __name__ == "__main__":
    main()
