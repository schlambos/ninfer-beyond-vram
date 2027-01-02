# Qwen4-35B-A3B on NBV

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a 35B-total, 3B-active MoE with 256
routed experts of width 512 per layer, eight per token, an MTP block and a hashed n-gram table. It
builds in `nbv-trunk` through the `qwen4_exp` family (the same family that runs Agnes 3.1) and is
served by `ninfer-serve`.

NBV's fleet-tested live configurations are Agnes 3.1 Pro, Agnes 3.1 Flash, Mistral 5 Nano /
NemoChonk Unbound and Inkling 2 Mini. **Qwen4-35B-A3B has contributor-tested results on a desktop
RTX 3070 8 GB** (clearly labeled contributor-tested, not fleet-measured):

- Decode: **121.6 / 122.9 / 115.0 / 120.7 tok/s** at 4K / 32K / 128K / 256K; code edit
  **252.9–273.5 tok/s**.
- Prefill: **4,500 / 4,482 / 4,093 / 3,758 tok/s** at 4K / 32K / 128K / 256K.
- **7,713 MiB** peak VRAM / **18.8 GiB** host RSS; **23/24** behavior gate (0 hallucinations).
- Looped-Qwen4 (`T=3`, 72L, MTP): decode **76.5 / 76.9 / 74.7 tok/s** at 4K / 32K / 128K; code edit
  **148.7–156.7 tok/s**; prefill **2,433 / 2,396 / 2,180 tok/s**.

See [benchmarks](../benchmarks.md).

## Weights and conversion

Published `.ninfer` artifacts are available on Hugging Face, including
[`WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all)
and the BF16 n-gram table
[`WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all).
To convert from Unsloth or ISTA-DASLab GGUFs, see [Qwen4 conversion](../../qwen4-conversion.md) and
the [model-conversion recipes](../../model-conversion.md#qwen4-35b-a3b-gguf-releases). The model
and quantized releases carry their own licenses.

## Launch

See [getting started](../getting-started.md#4-launch) for the Qwen4-35B-A3B example command
(host-resident experts, n-gram table, MTP and context lookup). Adjust `--expert-residency`,
`--expert-cache-mib` and `--max-context` to your GPU and RAM; the upstream
[Qwen4 guide](../../qwen4-35b-a3b.md) documents the full option set.

[Back to the NBV overview](../../../README.md)
