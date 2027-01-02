# Inkling 2 Mini on NBV

Inkling 2 Mini (Thinking Machines) runs on `nbv-trunk` through the `inkling2` family, a looped
mixture-of-experts model of about 26.4B parameters with 3.4B active per token. The proven
configuration uses Unsloth's **UD-IQ4_XS** GGUF weights with the DSpark/DFlash2 drafter and
8-gram context lookup, served at 131,072 tokens on a 6 GB RTX 2060 Mobile with 32 GB RAM.

See the upstream [Inkling 2 reference](../../inkling2.md) for architecture, native formats and
conversion details.

## Verified configuration

- **Hardware:** laptop RTX 2060 Mobile 6 GB + 32 GB DDR4.
- **Quantization & decoding:** UD-IQ4_XS + DSpark (3 drafts, min-p 0.5) + 8-gram context lookup.
- **Context:** 131,072 tokens.
- **Residency:** host expert and embedding residency, with the GPU expert cache filled from free
  VRAM and an expert profile.

**Verified results** (seven greedy workloads):

| Workload | Prompt tokens | Output tokens | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| arithmetic | 27 | 45 | 34.66 | 70.75 |
| chat | 25 | 145 | 32.67 | 65.67 |
| tool | 123 | 58 | 28.56 | 42.67 |
| needle 1.4K | 1,432 | 103 | 35.36 | 282.99 |
| needle 4.7K | 4,666 | 71 | 42.91 | 376.11 |
| needle 32K | 32,001 | 71 | 36.08 | 468.69 |
| needle 65K | 65,034 | 71 | 29.33 | 374.74 |

## Weights

A ready NInfer artifact is published on Hugging Face at
[`WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all`](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all).
The model blocks stay in the GGUF's stored formats; only small router/convolution/norm tensors are
FP32. See the upstream [Inkling 2 conversion section](../../inkling2.md#converting) for the
`inkling2_gguf` recipe and vision/drafter companion files.

## Tested launch pattern

```bash
./build/apps/ninfer-serve <Inkling-2-Mini-UD-IQ4_XS>.ninfer \
  --model-id inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --max-context 131072 --max-concurrency 1 \
  --expert-residency host --embedding-residency host \
  --spec dspark --draft-tokens 3 --draft-min-p 0.5 \
  --lookup-ngram 8 \
  --expert-profile <expert-profile.json>
```

Keep pinned host memory available (`LimitMEMLOCK=infinity` / `ulimit -l unlimited`). Adjust paths
and profile files for your installation.

[Back to the NBV overview](../../../README.md)
