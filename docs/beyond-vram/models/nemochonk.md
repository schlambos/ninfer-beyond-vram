# Mistral 5 Nano / NemoChonk Unbound on NBV

Mistral 5 Nano 95B-A7B and the NemoChonk Unbound fine-tune run on `nbv-trunk` through the
`mistral5` family. The proven NBV configuration is the **STQ6 dense + MXFP4 routed** build
(`dense6`), served with MTP and context lookup on an 8 GB RTX 4070 Mobile with 64 GB DDR5.

The model has 95.2B total parameters with about 6.7B active, 28 routed MoE layers × 512 experts,
top-10 routing, and a 262,144-token tested context. See the upstream
[Mistral 5 reference](../../mistral5.md) for architecture and conversion details.

## Verified configuration

- **Hardware:** laptop RTX 4070 Mobile 8 GB + 64 GB DDR5.
- **Quantization & decoding:** STQ6 dense weights + original MXFP4 routed experts + MTP (2 drafts)
  + context lookup (`--lookup-ngram 6 --lookup-draft-tokens 5`), `--prefill-chunk 256`.
- **Context:** 262,144 tokens.

**Verified results** on `nbv-trunk` (six greedy requests matched the prior build 6/6 exactly):

| Request | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|
| smoke | 78.31 | 122.82 |
| parallel tools | 76.69 | 244.60 |
| code | 68.30 | 192.76 |
| prose | 66.10 | 187.45 |
| edit | 79.13 | 197.51 |
| 10K needle | 70.93 | 562.12 |
| **First six aggregate** | **71.66** | — |

Full details are in [benchmarks](../benchmarks.md).

## Weights

The NInfer-format Unbound release is published on Hugging Face at
[`schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer`](https://huggingface.co/schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer).
The tested NBV `dense6` artifact is a local six-bit dense re-encode of the Unbound weights with
MXFP4 routed experts; convert with the `mistral5_mxfp4` / `mistral5_gguf` recipes described in
[Mistral 5](../../mistral5.md#convert). The Mistral 5 Ecosystem Open-Weight License applies to the
weights.

## Tested launch pattern

```bash
./build/apps/ninfer-serve <dense6>.ninfer \
  --model-id Mistral-5-Nano-95B-A7B-Unbound \
  --host 127.0.0.1 --port 8080 --max-concurrency 1 \
  --max-context 262144 --expert-residency host \
  --structured-output \
  --spec mtp --draft-tokens 2 \
  --lookup-ngram 6 --lookup-draft-tokens 5 \
  --prefill-chunk 256
```

The tested deployment also used an optional Engram graft sidecar
(`--engram-graft <manifest>.json`). Add it only when you have the matching manifest and checkpoint
files. Keep pinned host memory available (`LimitMEMLOCK=infinity` / `ulimit -l unlimited`).

[Back to the NBV overview](../../../README.md)
