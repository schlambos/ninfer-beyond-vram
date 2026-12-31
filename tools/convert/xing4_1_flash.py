"""Streaming converter for XingChen-AGI/Xing4.1-Flash -> NInfer v4 artifact.

Implements the locked Xing4.1-Flash v4 artifact contract (ordinary generation, backbone
layers 0..44 + embed_tokens + model.norm + lm_head; optional Layer 45 MTP omitted):
  - High-precision trunk:
      * text/token_embedding: BF16 [131072, 4096] (host-mapped at runtime)
      * text/output_head, MLA (q_a, q_b, kv_a_mqa, kv_b [32768,512], output),
        dense MLP L0..L2 (gate, up, down separate), shared experts L3..L44
        (shared_gate, shared_up, shared_down separate): gguf_q8_0 (gguf_blocks_v1)
      * 12 full DSA indexers (layers 0,1,5,9,13,17,21,25,29,33,37,41):
        indexer/q_b BF16, indexer/k BF16, indexer/k_norm FP32, indexer/k_norm_bias FP32,
        indexer/proj FP32 (absent on all 33 "shared" layers)
      * All norms + 42 MoE routers & correction biases: FP32
  - Sensitivity-guided mixed-width OrbitQuant STQ routed experts (L3..L44):
      * moe/gate_up [256*4096, 4096] (per-expert [gate(2048); up(2048)])
      * moe/down    [256*4096, 2048]
      * Scattered across fast sm_86 streaming widths in {1.5, 1.75, 2, 2.5, 3, 4, 5}
        with RPBH auxiliaries (block_size="paper": 4096 / 2048, 1 round, absmax_int8).
      * Every STQ routed-expert object is 4 KiB-aligned via v4.Storage extents so all 4
        expert blobs (gate_up/down codes & norms) are exact 4 KiB multiples for O_DIRECT.
      * Codes are written in ascending order followed by buffered BF16 norms so ArtifactWriter
        computes v4 SHA-256 object digests on the fly without a 100 GiB re-read at finish().
      * Embeds calibration-only [42][256] routing counts in v4 section 12 profile.

Streams official Hugging Face shards 01..45 one rolling shard at a time (immediately reclaiming
each shard after encoding its layer, optionally prefetching shard i+1 while GPU STQ-encodes
shard i), plus two exact non-contiguous HTTP Range reads of Shard 46 (lm_head.weight and
model.norm.weight, ~1.00 GiB total). Zero hidden Hugging Face cache and zero second artifact copy.

Donor provenance:
  - tools/artifact/{writer,file_io,layouts,formats,schema,tensor_output,v4}.py (reused verbatim)
  - tools/convert/{gguf_blocks.py:quantize_q8_0, orbitquant.py:input_basis/_rotated/stq_absmax,
    fetch_tensors.py:_NoAuthOnRedirect, resources.py:_normalize_added_decoder/token_domain,
    hy4_flash.py:_load_resources} (ported/adapted)
  - /mnt/sn850/hy41/ampere-native/models/pack_candD.py (4 KiB v4.Storage extent alignment pattern)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import signal
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tools.artifact import v4
from tools.artifact.formats import TRELLIS_FORMATS, get_format
from tools.artifact.layouts import align_up, trellis_tiles_geometry
from tools.artifact.schema import ResourceSpec, TensorSpec, plan_objects
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter

from .gguf_blocks import quantize_q8_0
from .orbitquant import input_basis
from .resources import _dump_json, _normalize_added_decoder, token_domain

ARCHITECTURES = ("Xing4_1FlashForCausalLM",)
CANONICAL_ARCHITECTURE = "Xing4_1FlashForCausalLM"
RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
DEFAULT_REPO = "XingChen-AGI/Xing4.1-Flash"
DEFAULT_REV = "a10e20b6a9dac89188a5c71feb858e659e0b8654"
FAST_STREAMING_WIDTHS = (1.5, 1.75, 2, 2.5, 3, 4, 5)
FULL_INDEXER_LAYERS = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}

_DTYPES = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
}


def width_format(w: int | float) -> str:
    if w not in FAST_STREAMING_WIDTHS:
        raise ValueError(f"width {w} not in fast streaming widths {FAST_STREAMING_WIDTHS}")
    rate = int(round(w * 16))
    return f"stq{rate / 16:g}_row_bf16".replace(".", "_")


def text_config(source: dict, *, lora_norm_eps: float = 1e-6) -> dict:
    """Normalize official Xing4.1-Flash config.json to the locked NInfer v4 text config."""
    archs = source.get("architectures") or []
    if archs != [CANONICAL_ARCHITECTURE]:
        raise ValueError(f"expected architecture {CANONICAL_ARCHITECTURE!r}, got {archs!r}")
    if source.get("model_type") != "xing4_1_flash":
        raise ValueError(f"expected model_type 'xing4_1_flash', got {source.get('model_type')!r}")
    n_layers = int(source["num_hidden_layers"])
    indexer_types = list(source["indexer_types"])
    if len(indexer_types) != n_layers:
        raise ValueError(f"indexer_types length {len(indexer_types)} != {n_layers}")
    full_set = {i for i, t in enumerate(indexer_types) if t == "full"}
    if full_set != FULL_INDEXER_LAYERS:
        raise ValueError(f"unexpected full indexer layers {sorted(full_set)}")

    # Derive index_source_layer_ids: each layer points to most recent full indexer layer
    index_source = []
    last_full = -1
    for i, t in enumerate(indexer_types):
        if t == "full":
            last_full = i
        if last_full < 0:
            raise ValueError(f"layer {i} is shared before any full indexer layer")
        index_source.append(last_full)

    rs = source["rope_scaling"]
    return {
        "architectures": [CANONICAL_ARCHITECTURE],
        "model_type": "xing4_1_flash",
        "hidden_size": int(source["hidden_size"]),
        "vocab_size": int(source["vocab_size"]),
        "num_hidden_layers": n_layers,
        "max_position_embeddings": int(source["max_position_embeddings"]),
        "intermediate_size": int(source["intermediate_size"]),
        "first_k_dense_replace": int(source["first_k_dense_replace"]),
        "rms_norm_eps": float(source["rms_norm_eps"]),
        "lora_norm_eps": float(lora_norm_eps),
        "indexer_norm_eps": 1e-6,
        "num_attention_heads": int(source["num_attention_heads"]),
        "num_key_value_heads": int(source["num_key_value_heads"]),
        "q_lora_rank": int(source["q_lora_rank"]),
        "kv_lora_rank": int(source["kv_lora_rank"]),
        "qk_nope_head_dim": int(source["qk_nope_head_dim"]),
        "qk_rope_head_dim": int(source["qk_rope_head_dim"]),
        "v_head_dim": int(source["v_head_dim"]),
        "rope_theta": float(source["rope_theta"]),
        "rope_scaling": {
            "type": str(rs.get("type", "yarn")),
            "factor": float(rs["factor"]),
            "original_max_position_embeddings": int(rs["original_max_position_embeddings"]),
            "beta_fast": float(rs["beta_fast"]),
            "beta_slow": float(rs["beta_slow"]),
            "mscale": float(rs["mscale"]),
            "mscale_all_dim": float(rs["mscale_all_dim"]),
        },
        "index_n_heads": int(source["index_n_heads"]),
        "index_head_dim": int(source["index_head_dim"]),
        "index_topk": int(source["index_topk"]),
        "indexer_types": indexer_types,
        "index_source_layer_ids": index_source,
        "n_routed_experts": int(source["n_routed_experts"]),
        "num_experts_per_tok": int(source["num_experts_per_tok"]),
        "moe_intermediate_size": int(source["moe_intermediate_size"]),
        "n_shared_experts": int(source["n_shared_experts"]),
        "routed_scaling_factor": float(source["routed_scaling_factor"]),
        "norm_topk_prob": bool(source["norm_topk_prob"]),
        "scoring_func": str(source["scoring_func"]),
        "tie_word_embeddings": False,
        "bos_token_id": int(source["bos_token_id"]),
        "eos_token_id": int(source["eos_token_id"]),
        "pad_token_id": int(source["pad_token_id"]),
    }


def _load_resources(root: Path, vocab: int):
    """Ported from tools/convert/hy4_flash.py:_load_resources."""
    references, payloads = {}, {}
    for role in RESOURCES:
        path = root / role
        data = path.read_bytes()
        if not data:
            raise ValueError(f"{path}: resource is empty")
        oid = f"resource/text/{role}"
        references[role] = oid
        payloads[oid] = data
    tokenizer = json.loads(payloads["resource/text/tokenizer.json"])
    tokenizer_config = json.loads(payloads["resource/text/tokenizer_config.json"])
    if _normalize_added_decoder(tokenizer, tokenizer_config):
        payloads["resource/text/tokenizer_config.json"] = _dump_json(tokenizer_config)
    count, special = token_domain(tokenizer, tokenizer_config, vocab)
    return references, payloads, count, special


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Ported from tools/convert/fetch_tensors.py:_NoAuthOnRedirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


class HubShardFetcher:
    """Zero-cache parallel Range downloader + Range reader for Hugging Face safetensors shards."""

    def __init__(self, repo: str, revision: str, rolling_dir: Path, workers: int = 6) -> None:
        self.repo = repo
        self.revision = revision
        self.base_url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision)}"
        self.rolling_dir = rolling_dir
        self.rolling_dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.bytes_downloaded = 0

    def _open(self, url: str, byte_range: tuple[int, int] | None = None, method: str = "GET", timeout: int = 180):
        req = urllib.request.Request(url, method=method)
        if byte_range is not None:
            req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1] - 1}")
        if os.environ.get("HF_TOKEN") and urllib.parse.urlsplit(url).hostname == "huggingface.co":
            req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
        return urllib.request.build_opener(_NoAuthOnRedirect).open(req, timeout=timeout)

    def fetch_range(self, filename: str, begin: int, end: int, retries: int = 10) -> bytes:
        url = f"{self.base_url}/{urllib.parse.quote(filename)}"
        expected = end - begin
        chunk_sz = 32 * 1024 * 1024
        out = bytearray(expected)
        pos = 0
        while pos < expected:
            a = begin + pos
            b = min(end, a + chunk_sz)
            want = b - a
            for attempt in range(retries):
                try:
                    with self._open(url, (a, b), timeout=180) as r:
                        buf = r.read()
                    if len(buf) != want:
                        raise OSError(f"{filename} [{a}:{b}]: got {len(buf)}/{want}")
                    out[pos : pos + want] = buf
                    self.bytes_downloaded += want
                    break
                except Exception as exc:
                    if attempt + 1 == retries:
                        raise
                    time.sleep(min(30, 2 ** min(attempt, 4)))
            pos += want
        return bytes(out)

    def fetch_header(self, filename: str) -> tuple[int, dict, int]:
        url = f"{self.base_url}/{urllib.parse.quote(filename)}"
        for attempt in range(8):
            try:
                with self._open(url, (0, 8), timeout=60) as r:
                    prefix = r.read(8)
                    cr = r.headers.get("Content-Range", "")
                if len(prefix) != 8:
                    raise OSError(f"{filename}: short header prefix")
                total = int(cr.rsplit("/", 1)[1]) if "/" in cr else -1
                hdr_len = struct.unpack("<Q", prefix)[0]
                hdr_bytes = self.fetch_range(filename, 8, 8 + hdr_len)
                return 8 + hdr_len, json.loads(hdr_bytes.decode("utf-8")), total
            except Exception as exc:
                if attempt + 1 == 8:
                    raise
                time.sleep(min(20, 2 ** attempt))
        raise RuntimeError("unreachable")

    def download_shard(self, filename: str, dest: Path | None = None, retries: int = 12) -> Path:
        dest = dest or (self.rolling_dir / filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _, _, expected = self.fetch_header(filename)
        if dest.exists():
            if dest.stat().st_size == expected:
                return dest
            dest.unlink()

        part = dest.with_suffix(dest.suffix + ".part")
        hub_url = f"{self.base_url}/{urllib.parse.quote(filename)}"
        t0 = time.perf_counter()
        workers = 1 if expected < 1024 * 1024 * 1024 else self.workers
        chunk_sz = 32 * 1024 * 1024
        ranges = [(off, min(expected, off + chunk_sz)) for off in range(0, expected, chunk_sz)]
        fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, expected)
            with self._open(hub_url, method="HEAD", timeout=60) as r:
                cdn_url = r.geturl()

            def fetch_chunk(span: tuple[int, int]) -> int:
                nonlocal cdn_url
                a, b = span
                want = b - a
                for attempt in range(retries):
                    try:
                        if attempt >= 2:
                            with self._open(hub_url, method="HEAD", timeout=60) as r:
                                cdn_url = r.geturl()
                        with self._open(cdn_url, (a, b), timeout=180) as r:
                            buf = r.read()
                        if len(buf) != want:
                            raise OSError(f"{filename} chunk {a}..{b}: got {len(buf)}/{want}")
                        mv = memoryview(buf)
                        written = 0
                        while written < want:
                            n = os.pwrite(fd, mv[written:], a + written)
                            if n <= 0:
                                raise OSError(f"short pwrite at {a + written}")
                            written += n
                        if hasattr(os, "posix_fadvise"):
                            os.posix_fadvise(fd, a, want, os.POSIX_FADV_DONTNEED)
                        return want
                    except Exception as exc:
                        if attempt + 1 == retries:
                            raise
                        wait = min(30, 2 ** min(attempt, 4))
                        print(f"  [retry {attempt+1}/{retries}] {filename} {a}..{b}: {exc}; sleep {wait}s", flush=True)
                        time.sleep(wait)
                raise RuntimeError("unreachable")

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                got = sum(ex.map(fetch_chunk, ranges))
            assert got == expected, f"{filename}: got {got} != {expected}"
            self.bytes_downloaded += got
            os.fdatasync(fd)
        finally:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        part.rename(dest)
        dt = time.perf_counter() - t0
        print(f"  [fetch] {filename}: {expected/1024**3:.3f} GiB in {dt:.1f}s ({expected/1024**2/max(dt,1e-6):.1f} MiB/s)", flush=True)
        return dest


class LocalShard:
    """Bounded pread reader with posix_fadvise cache eviction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.base = 8 + hdr_len
        self.header = json.loads(os.pread(self.fd, hdr_len, 8).decode("utf-8"))

    def close(self) -> None:
        if self.fd >= 0:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> LocalShard:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def read_tensor(self, name: str) -> torch.Tensor:
        entry = self.header[name]
        dtype, elem_bytes = _DTYPES[entry["dtype"]]
        shape = tuple(entry["shape"])
        b0, b1 = entry["data_offsets"]
        nbytes = b1 - b0
        assert nbytes == math.prod(shape) * elem_bytes, f"{name}: size mismatch"
        off = self.base + b0
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        done = 0
        while done < nbytes:
            chunk = os.pread(self.fd, min(nbytes - done, 1 << 28), off + done)
            if not chunk:
                raise OSError(f"{self.path}:{name}: EOF at {done}/{nbytes}")
            mv[done : done + len(chunk)] = chunk
            done += len(chunk)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.fd, off, nbytes, os.POSIX_FADV_DONTNEED)
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)


class HadamardCache:
    """Cached RPBH rotation matrices on GPU (exact math of tools/convert/orbitquant.py:_rotated)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._hadamard: dict[int, torch.Tensor] = {}
        self._tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._aux: dict[int, dict] = {}
        self._cfg = SimpleNamespace(
            rotation_seed=0,
            block_size="paper",
            rotation_rounds="auto",
            activation_quantizer="absmax_int8",
        )

    def auxiliaries(self, width: int) -> dict:
        if width not in self._aux:
            self._aux[width] = input_basis(self._cfg, width)
        return self._aux[width]

    def _get_hadamard(self, block: int) -> torch.Tensor:
        if block not in self._hadamard:
            h = torch.ones(1, 1, device=self.device, dtype=torch.float32)
            while h.shape[0] < block:
                h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
            self._hadamard[block] = (h / (block ** 0.5)).contiguous()
        return self._hadamard[block]

    def rotate(self, rows: torch.Tensor) -> torch.Tensor:
        k = rows.shape[1]
        if k not in self._tables:
            aux = self.auxiliaries(k)
            perm = torch.from_numpy(np.frombuffer(aux["rpbh_permutation"].data, "<i4").reshape(aux["rpbh_permutation"].shape).copy()).to(self.device, dtype=torch.long)
            signs = torch.from_numpy(np.frombuffer(aux["rpbh_signs"].data, "i1").reshape(aux["rpbh_signs"].shape).copy()).to(self.device, dtype=torch.float32)
            self._tables[k] = (perm, signs)
        perm, signs = self._tables[k]
        rounds, blocks, block = perm.shape
        had = self._get_hadamard(block)
        out = rows.to(device=self.device, dtype=torch.float32)
        for r in range(rounds):
            turned = out[:, perm[r].reshape(-1)] * signs[r].reshape(-1)
            out = (turned.reshape(-1, blocks, block) @ had).reshape(rows.shape)
        return out


def encode_stq_expert(rows: torch.Tensor, bits: int | float, had_cache: HadamardCache) -> tuple[bytes, bytes, float, float]:
    """Encode [N, K] matrix into STQ tiles + optimal BF16 row norms (exact tools/convert/orbitquant.py:stq_absmax)."""
    from orbitquant.codebooks.stq import decode_stq
    from orbitquant.trellis import encode_stq

    n, k = rows.shape
    rot = had_cache.rotate(rows)
    scale = rot.norm(dim=1).clamp_min(1e-10) * (k ** -0.5)
    tiles = encode_stq(rot / scale[:, None], bits=bits)
    codes = decode_stq(tiles, bits=bits, out_features=n, in_features=k).to(torch.float32)
    energy = (codes * codes).sum(dim=1)
    fit = (codes * rot).sum(dim=1) / energy.clamp_min(1e-10)
    norms = (torch.where(fit > 0, fit, scale) * (k ** 0.5)).to(torch.bfloat16)

    recon = codes * norms.float()[:, None] * (k ** -0.5)
    sq_err = float((recon - rot).to(torch.float64).square().sum().item())
    src_en = float(rot.to(torch.float64).square().sum().item())

    tile_bytes = tiles.detach().cpu().contiguous().numpy().tobytes()
    norm_bytes = norms.detach().cpu().contiguous().view(torch.uint16).numpy().astype("<u2").tobytes()
    del rot, scale, tiles, codes, energy, fit, norms, recon
    return tile_bytes, norm_bytes, sq_err, src_en


def write_q8_0(writer: ArtifactWriter, oid: str, tensor: torch.Tensor, chunk_rows: int = 512) -> None:
    """Write [N, K] tensor as gguf_q8_0 via exact tools/convert/gguf_blocks.py:quantize_q8_0."""
    n, k = tensor.shape
    out = TensorOutput(writer, oid)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        vals = tensor[r0:r1].to(torch.float32).numpy()
        blk = quantize_q8_0(vals)
        out.write_codes(r0, torch.from_numpy(blk), torch.empty(0, dtype=torch.uint8))


def write_direct(writer: ArtifactWriter, oid: str, tensor: torch.Tensor, fmt: str) -> None:
    out = TensorOutput(writer, oid)
    if fmt == "fp32":
        t = tensor.to(torch.float32).contiguous()
    elif fmt == "bf16":
        t = tensor.to(torch.bfloat16).contiguous()
    else:
        raise ValueError(f"unsupported direct fmt {fmt}")
    out.write_values(0, t.reshape(-1))


def plan_xing_artifact(
    cfg: dict,
    plan: dict,
    resources_payloads: dict[str, bytes],
    had_cache: HadamardCache,
    *,
    expert_mode: str = "stq",
    max_layers: int | None = None,
):
    """Build complete v4 ArtifactWriter specs, bindings, uses, 4 KiB-aligned v4.Storage, and shard worklist."""
    n_layers = max_layers if max_layers is not None else cfg["num_hidden_layers"]
    h = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    q_lora = cfg["q_lora_rank"]
    kv_lora = cfg["kv_lora_rank"]
    qk_nope = cfg["qk_nope_head_dim"]
    qk_rope = cfg["qk_rope_head_dim"]
    qk_dim = qk_nope + qk_rope
    v_dim = cfg["v_head_dim"]
    nh = cfg["num_attention_heads"]
    ih = cfg["index_n_heads"]
    idim = cfg["index_head_dim"]
    inter = cfg["intermediate_size"]
    moe_inter = cfg["moe_intermediate_size"]
    n_exp = cfg["n_routed_experts"]
    first_dense = cfg["first_k_dense_replace"]

    specs: list[ResourceSpec | TensorSpec] = []
    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    expert_oid_set: set[str] = set()
    # Maps object_id -> metadata needed during shard streaming
    jobs_by_shard: dict[int, list[dict]] = {s: [] for s in range(1, n_layers + 1)}
    jobs_by_shard[46] = []

    # 1. Resources
    for oid, data in resources_payloads.items():
        specs.append(ResourceSpec(oid, len(data)))

    weight_idx = 0

    def add_tensor(param_name: str, shape: tuple[int, ...], fmt: str, layout: str, shard: int, hf_name: str,
                   use_input: str | None = None, policy: str = "AllowA8") -> str:
        nonlocal weight_idx
        oid = f"weight/{weight_idx:06d}"
        weight_idx += 1
        specs.append(TensorSpec(oid, shape, fmt, layout))
        bindings[param_name] = {"object": oid}
        if use_input is not None:
            uses.append({"parameter": param_name, "input": use_input, "activation_policy": policy})
        jobs_by_shard[shard].append({
            "kind": "tensor", "oid": oid, "param": param_name, "hf_name": hf_name, "fmt": fmt, "shape": shape,
        })
        return oid

    # 2. Shared RPBH auxiliaries for K=4096 (gate_up) and K=2048 (down)
    aux_specs_and_data: list[tuple[TensorSpec, bytes]] = []
    aux_oids: dict[int, dict[str, str]] = {}
    if expert_mode == "stq" and n_layers > first_dense:
        aux_idx = 0
        for width in (h, moe_inter):
            aux_oids[width] = {}
            for role, av in had_cache.auxiliaries(width).items():
                aid = f"auxiliary/{aux_idx:06d}"
                aux_idx += 1
                spec = TensorSpec(aid, av.shape, av.format, "contiguous_le_v1")
                aux_specs_and_data.append((spec, av.data))
                aux_oids[width][role] = aid

    # 3. Shard 01..n_layers in strict monotonic shard order!
    add_tensor("text/token_embedding", (vocab, h), "bf16", "contiguous_le_v1", 1, "model.embed_tokens.weight")

    for i in range(n_layers):
        shard = i + 1
        p = f"text/layers/{i}/"
        hp = f"model.layers.{i}."
        a = p + "attention/"
        ha = hp + "self_attn."

        add_tensor(p + "input_norm", (h,), "fp32", "contiguous_le_v1", shard, hp + "input_layernorm.weight")
        add_tensor(p + "post_attention_norm", (h,), "fp32", "contiguous_le_v1", shard, hp + "post_attention_layernorm.weight")

        add_tensor(a + "q_a", (q_lora, h), "gguf_q8_0", "gguf_blocks_v1", shard, ha + "q_a_proj.weight", p + "attn_input", "AllowA8")
        add_tensor(a + "q_a_norm", (q_lora,), "fp32", "contiguous_le_v1", shard, ha + "q_a_layernorm.weight")
        add_tensor(a + "q_b", (nh * qk_dim, q_lora), "gguf_q8_0", "gguf_blocks_v1", shard, ha + "q_b_proj.weight", a + "q_a_out", "AllowA8")
        add_tensor(a + "kv_a_mqa", (kv_lora + qk_rope, h), "gguf_q8_0", "gguf_blocks_v1", shard, ha + "kv_a_proj_with_mqa.weight", p + "attn_input", "AllowA8")
        add_tensor(a + "kv_a_norm", (kv_lora,), "fp32", "contiguous_le_v1", shard, ha + "kv_a_layernorm.weight")
        add_tensor(a + "kv_b", (nh * (qk_nope + v_dim), kv_lora), "gguf_q8_0", "gguf_blocks_v1", shard, ha + "kv_b_proj.weight", a + "kv_latent", "AllowA8")
        add_tensor(a + "output", (h, nh * v_dim), "gguf_q8_0", "gguf_blocks_v1", shard, ha + "o_proj.weight", a + "attn_out", "AllowA8")

        if cfg["indexer_types"][i] == "full":
            ix = p + "indexer/"
            hix = ha + "indexer."
            add_tensor(ix + "q_b", (ih * idim, q_lora), "bf16", "contiguous_le_v1", shard, hix + "wq_b.weight", a + "q_a_out", "A16Only")
            add_tensor(ix + "k", (idim, h), "bf16", "contiguous_le_v1", shard, hix + "wk.weight", p + "attn_input", "A16Only")
            add_tensor(ix + "k_norm", (idim,), "fp32", "contiguous_le_v1", shard, hix + "k_norm.weight")
            add_tensor(ix + "k_norm_bias", (idim,), "fp32", "contiguous_le_v1", shard, hix + "k_norm.bias")
            add_tensor(ix + "proj", (ih, h), "fp32", "contiguous_le_v1", shard, hix + "weights_proj.weight")

        if i < first_dense:
            add_tensor(p + "mlp/gate", (inter, h), "gguf_q8_0", "gguf_blocks_v1", shard, hp + "mlp.gate_proj.weight", p + "mlp_input", "AllowA8")
            add_tensor(p + "mlp/up", (inter, h), "gguf_q8_0", "gguf_blocks_v1", shard, hp + "mlp.up_proj.weight", p + "mlp_input", "AllowA8")
            add_tensor(p + "mlp/down", (h, inter), "gguf_q8_0", "gguf_blocks_v1", shard, hp + "mlp.down_proj.weight", p + "mlp_product", "AllowA8")
        else:
            m = p + "moe/"
            hm = hp + "mlp."
            add_tensor(m + "router", (n_exp, h), "fp32", "contiguous_le_v1", shard, hm + "gate.weight")
            add_tensor(m + "router_bias", (n_exp,), "fp32", "contiguous_le_v1", shard, hm + "gate.e_score_correction_bias")
            add_tensor(m + "shared_gate", (moe_inter, h), "gguf_q8_0", "gguf_blocks_v1", shard, hm + "shared_experts.gate_proj.weight", m + "input", "AllowA8")
            add_tensor(m + "shared_up", (moe_inter, h), "gguf_q8_0", "gguf_blocks_v1", shard, hm + "shared_experts.up_proj.weight", m + "input", "AllowA8")
            add_tensor(m + "shared_down", (h, moe_inter), "gguf_q8_0", "gguf_blocks_v1", shard, hm + "shared_experts.down_proj.weight", m + "shared_product", "AllowA8")

            if expert_mode == "stq":
                lplan = plan["layers"][str(i)]
                for bank, rows_per_e, k_dim, use_in, widths_list in (
                    ("gate_up", 2 * moe_inter, h, m + "input", lplan["gate_up_widths"]),
                    ("down", h, moe_inter, m + "product", lplan["down_widths"]),
                ):
                    param_name = m + bank
                    # Group experts by their assigned STQ width (exact Recipe.scatter semantics)
                    by_w: dict[int | float, list[int]] = {}
                    for e, w_val in enumerate(widths_list):
                        w_key = int(w_val) if float(w_val).is_integer() else float(w_val)
                        by_w.setdefault(w_key, []).append(e)

                    # Emit one TensorSpec per width present in this layer's bank
                    width_oids: dict[int | float, str] = {}
                    exp_pos_in_obj: dict[int, tuple[str, int]] = {}
                    for w_key in sorted(by_w):
                        exps = by_w[w_key]
                        fmt_name = width_format(w_key)
                        oid = f"weight/{weight_idx:06d}"
                        weight_idx += 1
                        specs.append(TensorSpec(oid, (len(exps) * rows_per_e, k_dim), fmt_name, "trellis_tiles_m16_v1"))
                        expert_oid_set.add(oid)
                        width_oids[w_key] = oid
                        for idx_in_obj, e in enumerate(exps):
                            exp_pos_in_obj[e] = (oid, idx_in_obj)
                        jobs_by_shard[shard].append({
                            "kind": "stq_bank", "oid": oid, "layer": i, "bank": bank,
                            "bits": w_key, "fmt": fmt_name, "experts": exps,
                            "rows_per_e": rows_per_e, "k_dim": k_dim,
                        })

                    # Build logical-order parts list merging consecutive experts from same object
                    parts: list[dict] = []
                    elems_per_e = rows_per_e * k_dim
                    for e in range(n_exp):
                        oid, idx_in_obj = exp_pos_in_obj[e]
                        r0 = idx_in_obj * elems_per_e
                        r1 = r0 + elems_per_e
                        if parts and parts[-1]["object"] == oid and parts[-1]["range"][1] == r0:
                            parts[-1]["range"][1] = r1
                        else:
                            parts.append({"object": oid, "range": [r0, r1]})

                    if len(parts) == 1:
                        bindings[param_name] = {"object": parts[0]["object"]}
                    else:
                        bindings[param_name] = {"parts": parts}

                    uses.append({
                        "parameter": param_name,
                        "input": use_in,
                        "activation_policy": "AllowA8",
                        "auxiliaries": {role: {"object": aid} for role, aid in aux_oids[k_dim].items()},
                    })
            else:
                raise ValueError(f"unsupported expert_mode {expert_mode!r}")

    # 4. Shard 46: final_norm + output_head (non-contiguous HTTP Range reads!)
    add_tensor("text/final_norm", (h,), "fp32", "contiguous_le_v1", 46, "model.norm.weight")
    add_tensor("text/output_head", (vocab, h), "gguf_q8_0", "gguf_blocks_v1", 46, "lm_head.weight", "text/final_hidden", "AllowA8")

    # 5. Append auxiliary specs
    for spec, _ in aux_specs_and_data:
        specs.append(spec)

    # 6. Plan object offsets & 4 KiB physical v4.Storage extents for all routed expert objects
    #    (Adapted directly from /mnt/sn850/hy41/ampere-native/models/pack_candD.py!)
    planned = plan_objects(specs)
    extents: list[v4.Extent] = []
    logical = 0
    physical = 0
    for obj in planned:
        if obj.offset > logical:
            gap = obj.offset - logical
            physical += (logical - physical) % 256
            extents.append(v4.Extent(logical, physical, gap))
            physical += gap
            logical = obj.offset
        if obj.id in expert_oid_set:
            physical = align_up(physical, 4096)
            extents.append(v4.Extent(obj.offset, physical, obj.bytes))
            physical += obj.bytes
        else:
            physical += (obj.offset - physical) % 256
            extents.append(v4.Extent(obj.offset, physical, obj.bytes))
            physical += obj.bytes
        logical = obj.offset + obj.bytes

    storage = v4.Storage(extents)
    return specs, bindings, uses, storage, aux_specs_and_data, jobs_by_shard


def convert_xing41(
    *,
    hf_meta_dir: Path,
    precision_plan_path: Path,
    output_path: Path,
    rolling_dir: Path,
    repo: str = DEFAULT_REPO,
    revision: str = DEFAULT_REV,
    lora_norm_eps: float = 1e-6,
    device: str = "cuda",
    prefetch_next: bool = False,
    progress_path: Path | None = None,
) -> dict:
    """Stream-convert official Xing4.1-Flash shards into one v4 .ninfer artifact."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    t_start = time.perf_counter()

    raw_cfg = json.loads((hf_meta_dir / "config.json").read_text(encoding="utf-8"))
    cfg = text_config(raw_cfg, lora_norm_eps=lora_norm_eps)
    plan = json.loads(precision_plan_path.read_text(encoding="utf-8"))
    refs, res_payloads, tok_count, special_ids = _load_resources(hf_meta_dir, cfg["vocab_size"])

    components = {"text": {"config": cfg, "resources": refs}}
    dev = torch.device(device)
    had_cache = HadamardCache(dev)

    specs, bindings, uses, storage, aux_specs_and_data, jobs_by_shard = plan_xing_artifact(
        cfg, plan, res_payloads, had_cache
    )
    profile = plan.get("profile_counts_42x256")

    print(
        f"Planned Xing4.1-Flash v4 artifact: {len(specs)} objects, "
        f"logical={storage.logical_bytes/1024**3:.3f} GiB, physical={storage.physical_bytes/1024**3:.3f} GiB",
        flush=True,
    )

    metadata = {
        "name": "Xing4.1-Flash",
        "lora_norm_eps": lora_norm_eps,
        "mean_routed_stq_bits": round(float(plan["actual_mean_bits"]), 4),
        "allocation_method": plan["method"],
    }
    provenance = {
        "source_repo": repo,
        "source_revision": revision,
        "precision_plan_sha256": hashlib.sha256(precision_plan_path.read_bytes()).hexdigest(),
        "conversion_method": "streamed_official_bf16_q8_0_trunk_sensitivity_mixed_stq",
        "mtp_layer_45": "omitted",
    }

    fetcher = HubShardFetcher(repo, revision, rolling_dir, workers=6)
    stq_err_by_width: dict[str, list[float]] = {}
    progress_log = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shards_done": []}
    peak_root_used = 0
    peak_sn850_used = 0

    def record_disk_peaks():
        nonlocal peak_root_used, peak_sn850_used
        s_r = os.statvfs("/")
        s_s = os.statvfs("/mnt/sn850")
        peak_root_used = max(peak_root_used, (s_r.f_blocks - s_r.f_bavail) * s_r.f_frsize)
        peak_sn850_used = max(peak_sn850_used, (s_s.f_blocks - s_s.f_bavail) * s_s.f_frsize)

    with ArtifactWriter(
        output_path,
        specs,
        components=components,
        bindings=bindings,
        uses=uses,
        metadata=metadata,
        provenance=provenance,
        version=4,
        storage=storage,
        profile=profile,
    ) as writer:
        # Write resources & auxiliaries upfront (small, ~10 MiB total)
        for oid, data in res_payloads.items():
            writer.write_object(oid, data)
        for spec, data in aux_specs_and_data:
            writer.write_object(spec.id, data)

        # Optional 1-shard background prefetcher (only when prefetch_next=True and disk permits)
        prefetch_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1) if prefetch_next else None
        prefetch_fut: concurrent.futures.Future | None = None

        def shard_filename(s: int) -> str:
            return f"model-{s:05d}-of-00046.safetensors"

        try:
            for s in range(1, cfg["num_hidden_layers"] + 1):
                t_s = time.perf_counter()
                fname = shard_filename(s)
                if prefetch_fut is not None:
                    shard_path = prefetch_fut.result()
                    prefetch_fut = None
                else:
                    shard_path = fetcher.download_shard(fname)

                # Kick off prefetch of shard s+1 while GPU encodes shard s (if enabled & s < 45)
                if prefetch_exec is not None and s < cfg["num_hidden_layers"]:
                    next_fname = shard_filename(s + 1)
                    prefetch_fut = prefetch_exec.submit(fetcher.download_shard, next_fname)

                record_disk_peaks()

                with LocalShard(shard_path) as local:
                    layer_jobs = jobs_by_shard[s]
                    # 1. Non-expert tensors
                    for job in layer_jobs:
                        if job["kind"] != "tensor":
                            continue
                        t = local.read_tensor(job["hf_name"])
                        if job["fmt"] == "gguf_q8_0":
                            write_q8_0(writer, job["oid"], t)
                        else:
                            write_direct(writer, job["oid"], t, job["fmt"])
                        del t

                    # 2. STQ routed expert banks — write codes sequentially, buffer tiny BF16 norms (<=2 MiB)
                    #    and emit norms once at end so ArtifactWriter hashes every object in 1 ascending pass!
                    for job in layer_jobs:
                        if job["kind"] != "stq_bank":
                            continue
                        oid = job["oid"]
                        layer = job["layer"]
                        bank = job["bank"]
                        bits = job["bits"]
                        fmt = job["fmt"]
                        exps = job["experts"]
                        rows_per_e = job["rows_per_e"]
                        k_dim = job["k_dim"]
                        g = trellis_tiles_geometry(fmt, (len(exps) * rows_per_e, k_dim))
                        code_cursor = 0
                        norm_buf = bytearray()
                        ep_prefix = f"model.layers.{layer}.mlp.experts."
                        for e in exps:
                            if bank == "gate_up":
                                wg = local.read_tensor(f"{ep_prefix}{e}.gate_proj.weight")
                                wu = local.read_tensor(f"{ep_prefix}{e}.up_proj.weight")
                                mat = torch.cat((wg, wu), dim=0)
                                del wg, wu
                            else:
                                mat = local.read_tensor(f"{ep_prefix}{e}.down_proj.weight")
                            t_bytes, n_bytes, sq_err, src_en = encode_stq_expert(mat, bits, had_cache)
                            del mat
                            writer.write_region(oid, code_cursor, t_bytes)
                            code_cursor += len(t_bytes)
                            norm_buf.extend(n_bytes)
                            acc = stq_err_by_width.setdefault(fmt, [0.0, 0.0, 0])
                            acc[0] += sq_err
                            acc[1] += src_en
                            acc[2] += 1
                        assert code_cursor == g.code_plane_bytes
                        if g.scale_plane_offset > g.code_plane_bytes:
                            writer.write_zeros(oid, g.code_plane_bytes, g.scale_plane_offset - g.code_plane_bytes)
                        writer.write_region(oid, g.scale_plane_offset, norm_buf)
                        assert len(norm_buf) == g.scale_plane_bytes
                        del norm_buf
                        torch.cuda.empty_cache()

                # Immediately reclaim rolling shard!
                shard_path.unlink(missing_ok=True)
                gc.collect()
                dt_s = time.perf_counter() - t_s
                elapsed = time.perf_counter() - t_start
                progress_log["shards_done"].append({"shard": s, "seconds": round(dt_s, 1)})
                if progress_path is not None:
                    progress_path.write_text(json.dumps(progress_log, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[Pass 2 Shard {s:02d}/45] {dt_s:.1f}s (elapsed {elapsed/60:.1f}m, "
                    f"dl={fetcher.bytes_downloaded/1024**3:.1f} GiB)",
                    flush=True,
                )
        finally:
            if prefetch_fut is not None:
                try:
                    p_rem = prefetch_fut.result()
                    p_rem.unlink(missing_ok=True)
                except Exception:
                    pass
            if prefetch_exec is not None:
                prefetch_exec.shutdown(wait=False)

        # Shard 46: fetch ONLY model.norm.weight + lm_head.weight via 2 separate Range reads (~1.00 GiB!)
        print("[Pass 2 Shard 46] Non-contiguous Range reads for model.norm.weight + lm_head.weight...", flush=True)
        shard46 = "model-00046-of-00046.safetensors"
        base46, hdr46, _ = fetcher.fetch_header(shard46)
        for job in jobs_by_shard[46]:
            hf_name = job["hf_name"]
            entry = hdr46[hf_name]
            b0, b1 = entry["data_offsets"]
            raw = fetcher.fetch_range(shard46, base46 + b0, base46 + b1)
            dtype, _ = _DTYPES[entry["dtype"]]
            t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(tuple(entry["shape"]))
            if job["fmt"] == "gguf_q8_0":
                write_q8_0(writer, job["oid"], t)
            else:
                write_direct(writer, job["oid"], t, job["fmt"])
            del raw, t
        record_disk_peaks()
        artifact_id_hex = writer.artifact_id.hex()
        payload_bytes = writer.directory.payload_bytes
        print("[Pass 2] Finalizing v4 digests and atomic link publication...", flush=True)

    # Compute final artifact SHA-256 (streamed with posix_fadvise so page cache stays clean)
    print(f"[Pass 2] Computing full file SHA-256 of {output_path}...", flush=True)
    h_file = hashlib.sha256()
    fd = os.open(output_path, os.O_RDONLY)
    try:
        off = 0
        while True:
            buf = os.pread(fd, 16 * 1024 * 1024, off)
            if not buf:
                break
            h_file.update(buf)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, off, len(buf), os.POSIX_FADV_DONTNEED)
            off += len(buf)
    finally:
        os.close(fd)

    total_sec = time.perf_counter() - t_start
    rel_err_summary = {
        fmt: {
            "expert_projections": int(cnt),
            "relative_rms_error": math.sqrt(sq / max(en, 1e-30)),
        }
        for fmt, (sq, en, cnt) in sorted(stq_err_by_width.items())
    }
    report = {
        "output": str(output_path),
        "file_bytes": output_path.stat().st_size,
        "file_gib": output_path.stat().st_size / 1024**3,
        "file_sha256": h_file.hexdigest(),
        "artifact_id": artifact_id_hex,
        "payload_bytes": payload_bytes,
        "lora_norm_eps": lora_norm_eps,
        "source_repo": repo,
        "source_revision": revision,
        "total_bytes_downloaded": fetcher.bytes_downloaded,
        "total_seconds": total_sec,
        "peak_root_used_bytes": peak_root_used,
        "peak_sn850_used_bytes": peak_sn850_used,
        "stq_quantization_error": rel_err_summary,
        "precision_plan": str(precision_plan_path),
    }
    report_path = Path(str(output_path) + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Pass 2 COMPLETE] {output_path} ({report['file_gib']:.3f} GiB) sha256={report['file_sha256']} in {total_sec/60:.1f} min", flush=True)
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Stream-convert XingChen-AGI/Xing4.1-Flash to NInfer v4")
    ap.add_argument("--hf-meta", type=Path, required=True, help="Directory with config.json + tokenizer/template files")
    ap.add_argument("--plan", type=Path, required=True, help="precision_plan.json from plan_precision.py")
    ap.add_argument("--out", type=Path, required=True, help="Output .ninfer v4 path")
    ap.add_argument("--rolling-dir", type=Path, required=True, help="Directory for rolling 1-shard temp file (reclaimed per layer)")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--lora-norm-eps", type=float, default=1e-6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefetch-next", action="store_true", help="Overlap downloading shard i+1 while GPU encodes shard i (uses 2 shards = 24.64 GiB peak in rolling-dir)")
    ap.add_argument("--progress", type=Path, default=None)
    args = ap.parse_args(argv)
    convert_xing41(
        hf_meta_dir=args.hf_meta,
        precision_plan_path=args.plan,
        output_path=args.out,
        rolling_dir=args.rolling_dir,
        repo=args.repo,
        revision=args.revision,
        lora_norm_eps=args.lora_norm_eps,
        device=args.device,
        prefetch_next=args.prefetch_next,
        progress_path=args.progress,
    )


if __name__ == "__main__":
    main()
