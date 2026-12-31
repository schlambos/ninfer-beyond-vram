#!/usr/bin/env python3
"""Agnes 3.1 Pro pass 1: layer-streamed exact BF16 forward for the reference and the calibration.

The mathematics is the release's own `modeling_agnes_pro.py`: every block is an
`AgnesProTextDecoderLayer` built on the meta device and filled from the hub one visit at a time, so
no checkpoint-sized state exists. The model's own forward prefix (embedding, MRoPE positions,
causal and recurrent masks, the four-stream hyper-connection stack) is reproduced here and the
block loop is driven visit by visit.

  * Reference split: teacher-forced top-1 / top-5 / target log-probabilities and pooled NLL over
    the evaluation streams, for the converted artifact to be compared against.
  * Calibration split (disjoint streams): routing counts and the per-expert activation energy
    through the gate/up and down projections that the precision planner needs. The evaluation
    streams never contribute to any of it.
  * Identity evidence: every tensor of the repeated block (stored layers 20..31) is hashed as it
    streams; visits 24..31 run stored layers 20..23 again with their own state.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = "Agnes-AI/Agnes-3.1-Pro"
REVISION = "dee00f89ec797912d6edc350e737b75887aa23d1"
ALIASED = {24: 20, 25: 21, 26: 22, 27: 23, 28: 20, 29: 21, 30: 22, 31: 23}
HASHED_LAYERS = set(range(20, 32))
EMPTY_STATS = {"count": 0, "w2_x2_jg2": 0.0, "w2_x2_ju2": 0.0, "w2_m2": 0.0, "max_token": 0.0}


def empty_layer_record():
    return {"experts": {}, "out_sq_sum": 0.0, "cal_tokens": 0, "weight_energy": None}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--rolling", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True, help="the BF16 n-gram table artifact")
    parser.add_argument("--cal-streams", type=Path, required=True)
    parser.add_argument("--eval-streams", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-cal-tokens", type=int, default=1 << 30)
    parser.add_argument("--max-eval-tokens", type=int, default=1 << 30)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-cached-bytes", type=int, default=24 << 30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-visits", type=int, default=0,
                        help="stop after this many visits (machinery check)")
    parser.add_argument("--fake-ple", action="store_true",
                        help="machinery check only: zeros instead of the gathered n-gram rows")
    return parser.parse_args(argv)


def read_streams(directory: Path, tokenizer, max_len: int, max_tokens: int, label: str):
    """The directory's text streams as token id sequences, split at `max_len`, never across a
    stream boundary."""
    sequences, total = [], 0
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        for begin in range(0, len(ids), max_len):
            chunk = ids[begin:begin + max_len]
            if len(chunk) < 8:
                continue
            sequences.append({"stream": path.stem, "offset": begin, "tokens": chunk})
            total += len(chunk)
            if total >= max_tokens:
                print(f"{label}: {len(sequences)} sequences, {total} tokens (capped)", flush=True)
                return sequences
    print(f"{label}: {len(sequences)} sequences, {total} tokens", flush=True)
    return sequences


def gather_table_rows(table: Path, row_ids: np.ndarray, width: int, rows_total: int,
                      chunk_rows: int = 65536):
    """The table artifact's rows `row_ids`, read in one sequential scan."""
    from tools.artifact.reader import Artifact

    artifact = Artifact(table)
    binding = artifact.directory.bindings["ngram/table"]
    object_id = binding["parts"][0]["object"] if "parts" in binding else binding["object"]
    obj = artifact.by_id[object_id]
    if tuple(obj.shape) != (rows_total, width):
        raise ValueError(f"{table}: table is {obj.shape}, expected {(rows_total, width)}")
    wanted = np.unique(row_ids)
    out = np.zeros((len(wanted), width), dtype="<u2")
    for begin in range(0, rows_total, chunk_rows):
        end = min(rows_total, begin + chunk_rows)
        first = int(np.searchsorted(wanted, begin))
        last = int(np.searchsorted(wanted, end))
        if first == last:
            continue
        data = artifact.read_range(obj.offset + begin * width * 2, (end - begin) * width * 2)
        block = np.frombuffer(data, dtype="<u2").reshape(end - begin, width)
        out[first:last] = block[wanted[first:last] - begin]
    artifact.close()
    return wanted, out


class GatheredNgram(torch.nn.Module):
    """The PLE's hashed embedding for the sequence being run, from rows gathered once."""

    def __init__(self):
        super().__init__()
        self.embedding = None

    def forward(self, input_ids, past_key_values=None):
        return self.embedding


def validate_row_ids(config, descriptor, tokens, mine):
    """The hash this script uses must address the rows the release's own module addresses."""
    from agnes_ref import modeling_agnes_pro as modeling

    captured = {}

    class Tiny(torch.nn.Module):
        """Stands in for the 102 GiB table while the module computes its row ids."""

        def __init__(self, rows, dim):
            super().__init__()
            self.embedding_dim = dim
            self.weight = torch.zeros(1)

        def forward(self, ids):
            captured["ids"] = ids
            return torch.zeros(*ids.shape, descriptor["row_width"])

    real = modeling.nn.Embedding
    modeling.nn.Embedding = Tiny
    try:
        module = modeling.AgnesProTextNGramEmbedding(config, config.ple_embed_dim, 1, 0)
    finally:
        modeling.nn.Embedding = real
    module.ngram_embedding = Tiny(1, descriptor["row_width"])
    module(torch.tensor([tokens]), None)
    official = captured["ids"].reshape(len(tokens), -1).tolist()
    if official != mine:
        for index, (want, got) in enumerate(zip(official, mine)):
            if want != got:
                raise SystemExit(f"n-gram row mismatch at token {index}: {want} != {got}")
        raise SystemExit("n-gram row mismatch")
    print(f"n-gram hash validated against the release's module on {len(tokens)} tokens",
          flush=True)


def read_named(source, name: str, hash_it: bool = False):
    info = source.describe(name)
    tensor = source.read_flat(name).reshape(tuple(info.shape))
    digest = hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest() \
        if hash_it else None
    return tensor, digest


def load_layer(source, index: int, hash_it: bool):
    prefix = f"model.language_model.layers.{index}."
    state, digests = {}, {}
    for name in sorted(name for name in source.weight_map if name.startswith(prefix)):
        short = name[len(prefix):]
        if "ngram_embedding.shard_" in short:
            continue
        tensor, digest = read_named(source, name, hash_it)
        state[short] = tensor
        if digest:
            digests[name] = digest
    return state, digests


def instrumented_experts(layer, stats, mixed, config):
    """Per-expert activation energy through the gate/up and down projections of one MoE block."""
    experts = layer.mlp.experts
    hidden = mixed.reshape(-1, config.hidden_size)
    with torch.no_grad():
        _, weights, selected = layer.mlp.gate(hidden)
        mask = torch.nn.functional.one_hot(selected, num_classes=experts.num_experts + 1)
        mask = mask.permute(2, 1, 0)
        hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        x_sq = hidden.float().square().sum(-1)
        for hit in hits:
            index = int(hit[0])
            if index == experts.num_experts:
                continue
            positions, token_index = torch.where(mask[index])
            current = hidden[token_index]
            gate, up = torch.nn.functional.linear(current, experts.gate_up_proj[index]).chunk(2, -1)
            gate_f = gate.float()
            activation = torch.nn.functional.silu(gate_f)
            middle = activation * up.float()
            weight = weights[token_index, positions].float()
            sigmoid = torch.sigmoid(gate_f)
            jacobian = sigmoid * (1.0 + gate_f * (1.0 - sigmoid))
            entry = stats.setdefault(index, dict(EMPTY_STATS))
            contribution = weight.square() * x_sq[token_index]
            entry["count"] += int(token_index.numel())
            entry["w2_x2_jg2"] += float((contribution * jacobian.square().mean(-1)).sum())
            entry["w2_x2_ju2"] += float((contribution * activation.square().mean(-1)).sum())
            middle_sq = middle.square().sum(-1)
            entry["w2_m2"] += float((weight.square() * middle_sq).sum())
            entry["max_token"] = max(entry["max_token"],
                                     float((weight.square() * middle_sq).max()))


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    from transformers import AutoTokenizer
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    from agnes_ref import configuration_agnes_pro as configuration
    from agnes_ref import modeling_agnes_pro as modeling
    from tools.convert import agnes_pro, qwen4_exp
    from tools.convert.sources.remote_safetensors import RemoteSafetensorsSource

    raw = json.loads((args.hf_root / "config.json").read_text())
    normalized = agnes_pro.normalize_config(raw)
    full = configuration.AgnesProConfig.from_json_file(str(args.hf_root / "config.json"))
    config = full.text_config
    config._attn_implementation = "sdpa"
    source = RemoteSafetensorsSource(args.hf_root, REPO, REVISION, args.rolling,
                                     workers=args.workers,
                                     max_cached_bytes=args.max_cached_bytes, config=normalized)
    source.raw_config = raw

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_root))
    cal = read_streams(args.cal_streams, tokenizer, args.max_seq_len, args.max_cal_tokens,
                       "calibration")
    evl = read_streams(args.eval_streams, tokenizer, args.max_seq_len, args.max_eval_tokens,
                       "evaluation")
    if not cal or not evl:
        raise SystemExit("both splits need streams")

    # The n-gram rows of every token, gathered once from the table artifact.
    descriptor = qwen4_exp.ngram_config(normalized)
    heads = (descriptor["ngram_size"] - 1) * descriptor["heads_per_ngram"]
    width = descriptor["row_width"]
    all_tokens = [t for s in cal + evl for t in s["tokens"]]
    rows = agnes_pro.ngram_rows(all_tokens, descriptor, descriptor["eos_token_id"],
                                descriptor["vocab_size"])
    validate_row_ids(config, descriptor, all_tokens[:64], rows[:64])
    flat = np.asarray(rows, dtype=np.int64).reshape(-1)
    cal_tokens = sum(len(s["tokens"]) for s in cal)
    if args.fake_ple:
        ple = torch.zeros(len(flat), heads * width, dtype=torch.bfloat16)
        print("machinery check: zero n-gram rows", flush=True)
    else:
        wanted, values = gather_table_rows(args.table, flat, width, descriptor["rows"])
        ple = torch.from_numpy(values[np.searchsorted(wanted, flat)]).reshape(
            len(flat) // heads, heads * width)
        print(f"gathered {len(wanted)} distinct n-gram rows for {len(flat)} token-heads",
              flush=True)

    embed, _ = read_named(source, "model.language_model.embed_tokens.weight")
    embedding = torch.nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
    embedding.load_state_dict({"weight": embed}, assign=True)
    embedding = embedding.to(device)
    rotary = modeling.AgnesProTextRotaryEmbedding(config).to(device)
    del embed

    def prefix_of(sequence):
        ids = torch.tensor([sequence["tokens"]], device=device)
        embeds = embedding(ids)
        position_ids = torch.arange(ids.shape[1], device=device).view(1, 1, -1).expand(4, 1, -1)
        text_positions, position_ids = position_ids[0], position_ids[1:]
        mask_kwargs = {"config": config, "inputs_embeds": embeds, "attention_mask": None,
                       "past_key_values": None, "position_ids": text_positions,
                       "allow_is_causal_skip": False}
        masks = {"indexed_attention": create_causal_mask(**mask_kwargs),
                 "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
        conv_mask = masks["linear_attention"]
        ple_ids = ids if conv_mask is None else torch.where(conv_mask.bool(), ids,
                                                              config.eos_token_id)
        return ids, embeds.repeat(1, 1, config.hc_count), rotary(embeds, position_ids), \
            masks["indexed_attention"], conv_mask, ple_ids

    state_path = args.out / "visit_state.pt"
    stats_by_layer: dict[int, dict] = {}
    digests: dict[str, str] = {}
    start_visit = 0
    if args.resume and state_path.is_file():
        saved = torch.load(state_path, weights_only=False)
        cal_hidden, evl_hidden = saved["cal_hidden"], saved["evl_hidden"]
        stats_by_layer, digests = saved["stats"], saved["digests"]
        start_visit = saved["visit"]
        print(f"resuming at visit {start_visit}", flush=True)
    else:
        cal_hidden, evl_hidden = [None] * len(cal), [None] * len(evl)

    visits = config.num_hidden_layers if not args.smoke_visits else args.smoke_visits
    for visit in range(start_visit, visits):
        stored = ALIASED.get(visit, visit)
        started = time.perf_counter()
        with torch.device("meta"):
            layer = modeling.AgnesProTextDecoderLayer(config, stored)
        state, layer_digests = load_layer(source, stored, stored in HASHED_LAYERS)
        digests.update(layer_digests)
        missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
        missing = [name for name in missing if "ngram_embedding" not in name]
        if missing or unexpected:
            raise SystemExit(f"layer {stored}: missing {missing[:4]} unexpected {unexpected[:4]}")
        if layer.ple is not None:
            layer.ple.ple_embedding = GatheredNgram()
        layer = layer.to(device)
        del state
        experts = layer.mlp.experts
        inter = config.moe_intermediate_size
        gate_energy, up_energy, down_energy = [], [], []
        with torch.no_grad():
            for index in range(experts.num_experts):
                gate_energy.append(
                    float(experts.gate_up_proj[index, :inter].float().square().sum()))
                up_energy.append(
                    float(experts.gate_up_proj[index, inter:].float().square().sum()))
                down_energy.append(float(experts.down_proj[index].float().square().sum()))
        energies = {"gate": gate_energy, "up": up_energy, "down": down_energy}

        stats = {}
        out_sq_sum, cal_tokens = 0.0, 0
        for sequences, hiddens, collect, offset in ((cal, cal_hidden, True, 0),
                                                    (evl, evl_hidden, False, cal_tokens)):
            for index, sequence in enumerate(sequences):
                ids, hidden, embeddings, attention_mask, conv_mask, ple_ids = prefix_of(sequence)
                if hiddens[index] is not None:
                    hidden = hiddens[index].to(device=device, dtype=torch.bfloat16)
                if layer.ple is not None:
                    begin = offset + sum(len(s["tokens"]) for s in sequences[:index])
                    layer.ple.ple_embedding.embedding = ple[begin:begin + ids.shape[1]] \
                        .to(device).unsqueeze(0).to(torch.bfloat16)
                with torch.no_grad():
                    output = layer(hidden, position_embeddings=embeddings,
                                   attention_mask=attention_mask, conv_mask=conv_mask,
                                   past_key_values=None, ple_input_ids=ple_ids)
                    if collect:
                        mixed, _, _ = layer.mlp_hyper_connection(hidden)
                        instrumented_experts(layer, stats, mixed, config)
                hiddens[index] = output.to(torch.float32).cpu()
                if collect:
                    out_sq_sum += float(output.float().square().sum(-1).sum())
                    cal_tokens += output.shape[1]
                    del mixed
                del output, hidden
        # A repeated visit's statistics belong to the stored layer's weight.
        record = stats_by_layer.setdefault(stored, empty_layer_record())
        record["out_sq_sum"] += out_sq_sum
        record["cal_tokens"] += cal_tokens
        if record["weight_energy"] is None:
            record["weight_energy"] = energies
        for expert, entry in stats.items():
            merged = record["experts"].setdefault(expert, dict(EMPTY_STATS))
            for key in ("count", "w2_x2_jg2", "w2_x2_ju2", "w2_m2"):
                merged[key] += entry[key]
            merged["max_token"] = max(merged["max_token"], entry["max_token"])
        del layer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.save({"visit": visit + 1, "cal_hidden": cal_hidden, "evl_hidden": evl_hidden,
                    "stats": stats_by_layer, "digests": digests}, state_path)
        print(f"visit {visit} (stored layer {stored}): {time.perf_counter() - started:.1f}s, "
              f"{source.bytes_downloaded / 2 ** 30:.1f} GiB downloaded", flush=True)

    if args.smoke_visits:
        print("smoke run complete", flush=True)
        return 0

    # The final mixer and the head, then the reference predictions.
    with torch.device("meta"):
        mixer = modeling.AgnesProTextGatedResidual(config, use_combine=False)
    mixer_state = {}
    for name in sorted(source.weight_map):
        if name.startswith("model.language_model.hyper_connection_mixer."):
            tensor, _ = read_named(source, name)
            mixer_state[name.split("hyper_connection_mixer.", 1)[1]] = tensor
    mixer.load_state_dict(mixer_state, strict=True, assign=True)
    mixer = mixer.to(device)
    head, _ = read_named(source, "lm_head.weight")
    head = head.to(device)

    reference = []
    for index, sequence in enumerate(evl):
        hidden = evl_hidden[index].to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            final = mixer(hidden)
            # Position p predicts token p + 1: every position but the last is scored.
            length = final.shape[1]
            top1, top5, target_logprob = [], [], []
            for begin in range(0, length - 1, 128):
                end = min(length - 1, begin + 128)
                chunk = final[:, begin:end]
                logits = torch.nn.functional.linear(chunk.float(), head.float())
                logprobs = torch.log_softmax(logits, dim=-1)
                ids = torch.tensor(sequence["tokens"][begin + 1:end + 1], device=device)
                target = logprobs.gather(-1, ids.unsqueeze(0).unsqueeze(-1)).squeeze(-1).squeeze(0)
                _, indices = logprobs.topk(5, dim=-1)
                top1.append(indices[..., 0].squeeze(0).cpu())
                top5.append(indices.squeeze(0).cpu())
                target_logprob.append(target.cpu())
            top1 = torch.cat(top1).tolist()
            top5 = torch.cat(top5).tolist()
            target_logprob = torch.cat(target_logprob)
        nll = float(-target_logprob.mean())
        reference.append({"stream": sequence["stream"], "offset": sequence["offset"],
                          "tokens": len(sequence["tokens"]),
                          "scored_positions": len(target_logprob),
                          "top1": top1, "top5": top5,
                          "target_logprob": target_logprob.tolist(), "nll": nll,
                          "ppl": float(np.exp(nll))})
        del hidden, final
    (args.out / "reference.json").write_text(json.dumps({
        "model": REPO, "revision": REVISION, "dtype": "bfloat16",
        "attn_implementation": "sdpa", "sequences": reference}))
    (args.out / "identity.json").write_text(json.dumps({
        "aliased_visits": {str(k): v for k, v in ALIASED.items()}, "digests": digests}))
    (args.out / "calibration_stats.json").write_text(json.dumps({
        str(layer): {"experts": {str(expert): entry for expert, entry in record["experts"].items()},
                     "out_sq_sum": record["out_sq_sum"], "cal_tokens": record["cal_tokens"],
                     "weight_energy": record["weight_energy"]}
        for layer, record in stats_by_layer.items()}))
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
