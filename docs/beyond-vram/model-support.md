# Model support in NBV

All model families and converters live on the single branch `nbv-trunk` and are served by one
`ninfer-serve` binary. This page covers the proven configurations and the honest status of the
other families compiled in `nbv-trunk`.

## Proven fleet configurations

| Model | Family | Quantization & decoding | Context | Tested hardware | Guide |
|---|---|---|---|---|---|
| **Agnes 3.1 Pro** | `qwen4_exp` | EXL3 z256 + DFlash2 + n-gram lookup | 1,048,576 (1M) | Desktop RTX 3090 24 GB + 64 GB DDR4 | [Agnes 3.1](models/agnes31.md) |
| **Agnes 3.1 Flash** | `qwen4_exp` | Mixed STQ + MTP + n-gram lookup | 1,048,576 (1M); 262,144 (262K) on 6 GB | Laptop RTX 4070 Mobile 8 GB + 64 GB DDR5; Laptop RTX 2060 Mobile 6 GB + 32 GB DDR4 | [Agnes 3.1](models/agnes31.md) |
| **Mistral 5 Nano 95B-A7B / NemoChonk Unbound** | `mistral5` | STQ6 dense + MXFP4 routed + MTP + n-gram lookup | 262,144 (262K) | Laptop RTX 4070 Mobile 8 GB + 64 GB DDR5 | [Mistral 5 Nano](models/nemochonk.md) |
| **Inkling 2 Mini** | `inkling2` | UD-IQ4_XS + DSpark/DFlash2 drafter + n-gram lookup | 131,072 (131K) | Laptop RTX 2060 Mobile 6 GB + 32 GB DDR4 | [Inkling 2 Mini](models/inkling2.md) |
| **InfiX-V1-preview** | `infix_v1` | BF16 / FP32 + GGUF-MXFP4, single-slot `ninfer-serve`; optional DFlash2 sidecar | 33,792 | Desktop RTX 3090 24 GB + 64 GB DDR4 | [InfiX-V1](models/infix-v1.md) |

**Contributor-tested configuration:** Desktop RTX 3070 8 GB (`sm_86`, Ryzen 7 7800X3D AVX-512,
PCIe 4.0 x16, DDR5 ≥64 GB) with Agnes 3.1 Flash, Mistral 5 Nano / NemoChonk Unbound and
Qwen4-35B-A3B. Figures are in [benchmarks](benchmarks.md).

## Other compiled families in `nbv-trunk`

None of these has a live-verified trunk speed claim; they compile with the trunk build.

| Family | Status |
|---|---|
| `gemma4` | Compiled in `nbv-trunk`; no live-verified trunk speed claim. |
| `hy4_flash` | Compiled in `nbv-trunk`; no live-verified trunk speed claim. |
| `xing4_1_flash` | Compiled in `nbv-trunk`; no live-verified trunk speed claim. |
| `raon1` | Compiled in `nbv-trunk`; not load-tested on a Raon-1 artifact; no live-verified trunk speed claim. |
| `muse_glimmer` | Compiled in `nbv-trunk`; no live-verified trunk speed claim. |

Not built in `nbv-trunk`: `deepseek_v41`, `dexter` (cursor action server), `flint`, and the
`ngram-profile` tool. Their historical code is preserved in the `archive/*` tags.

## Weights and conversion

Ready `.ninfer` artifacts for supported families are published on Hugging Face; others are converted
from published checkpoints or GGUFs with `tools.convert`. Weight files are not stored in Git. See
[getting started](getting-started.md#3-get-weights-from-hugging-face), [conversion recipes](../model-conversion.md),
and each model guide.

[Back to the NBV overview](../../README.md)
