# NBV architecture

NInfer - Beyond VRAM (NBV) keeps NInfer-all's model families, `.ninfer` artifacts, converter,
executors and HTTP server, and specializes the parts that decide where weights live and how they
reach the arithmetic. It is a single unified engine on `nbv-trunk`.

## Three memory tiers

| Tier | Holds | Moves to the GPU by |
|---|---|---|
| VRAM | Dense trunk weights, KV cache, a cache of experts or FFN matrices, workspaces | Already there |
| Pinned system RAM | Colder experts or FFN rows, sometimes the token embedding and context snapshots | PCIe copy, or the CPU computes the product itself |
| NVMe (the artifact file) | Everything not cached above | File read into a staging buffer, then PCIe |

The engine sizes each tier at startup from measured free memory. NBV's main levers:

1. **Placement.** Which experts or matrices stay in VRAM, which in pinned RAM, and when to swap
   them. See [expert residency](engineering/expert-residency.md).
2. **Who computes a miss.** A CPU product from pinned RAM can be cheaper than a PCIe copy,
   depending on the card's link, the CPU and the batch width. See
   [hybrid inference](engineering/hybrid-inference.md).
3. **How many bytes move.** Lossless codecs shrink transfers without changing results; lossy
   formats shrink the model. NBV keeps these apart. See
   [weight compression](engineering/weight-compression.md) and
   [quantization](engineering/quantization.md).
4. **How many tokens each pass yields.** Draft models, MTP heads and n-gram lookup let one
   verification pass commit several tokens. See
   [speculative decoding](engineering/speculative-decoding.md).

## Native kernels and architectures

NBV has native C++/CUDA paths for Turing (`sm_75`), Ampere (`sm_86`) and Ada (`sm_89`) consumer
GPUs, and includes native kernels for:

- **EXL3** low-bit experts (including narrow/wide decode and prefill, and hybrid CPU paths),
- **OrbitQuant STQ** dense and expert matrices,
- **MXFP4** experts and scale formats,
- **GGUF / IQ** formats, including IQ4_XS, IQ2_S and related ggml blocks.

The unified trunk carries the architecture-specific work for all three GPU families; separate
per-model branches are no longer needed.

## Interfaces

One `ninfer-serve` process serves the OpenAI Chat Completions and Responses APIs, Anthropic
Messages, the llama.cpp-compatible completion and tokenizer endpoints, and retrieval/rerank
endpoints. The same artifact works with the `ninfer` CLI, `ninfer-perplexity` and the HTTP server.

## Long context

The proven Agnes 3.1 configurations serve up to 1,048,576 tokens on the tested RTX 3090 and RTX 4070
configurations and 262,144 tokens on the RTX 2060 Mobile; Mistral 5 Nano serves 262,144 tokens on
the RTX 4070 Mobile and Inkling 2 Mini serves 131,072 tokens on the RTX 2060 Mobile.

## Single-device scope

Every NBV result runs on one GPU in one machine. Upstream's multi-GPU pipeline and tensor-parallel
paths are inherited, but NBV's tested configurations are single-GPU.

## Lineage and credit

NBV distinguishes three kinds of code. **Inherited:** unchanged upstream work. **Adapted:** code
ported from another project and changed for a model or card, with the source named in the commit
and usually in a source comment. **NBV-specific:** written for NBV where no donor existed.

| Source | What NBV uses | Attribution |
|---|---|---|
| [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0) | The whole engine, model families, converter and HTTP server | Inherited; the engine license and notices are kept intact |
| [Neroued/ninfer](https://github.com/Neroued/ninfer) and the NInfer-3090 line | Upstream's origin | Inherited through upstream; see [CONTRIBUTORS.md](../../CONTRIBUTORS.md) |
| [iamwavecut/OrbitQuant](https://github.com/iamwavecut/OrbitQuant) (Apache-2.0) | STQ tile formats and rotations (`third_party/orbitquant_stq`) | Inherited and extended for NBV's STQ paths |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) PR #3932 by Orolol (MIT) | Cross-tokenizer Engram graft for Mistral 5 | Adapted for NBV |
| [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | Proxy-head, IQ vector-dot, Q8_0 MMA and NVFP4 CPU-row patterns | Adapted for NBV |
| [BenjaminBilbro/Flashbang](https://github.com/BenjaminBilbro/Flashbang) | Workspace aliasing, attention shared-memory compaction, fused GDP, expert prefetch and MTP projection work | Adapted for NBV |
| [thehun927/cascade-sm86](https://github.com/thehun927/cascade-sm86) (Sluice, Apache-2.0) | CPU worker chunk stealing, round pacing and LRFU cache measurements | Adapted for NBV |
| [ValerioDolci/capy-flash](https://github.com/ValerioDolci/capy-flash) | Continuation-aware expert residency and lent-bank refill | Adapted for NBV |
| Unsloth, ISTA-DASLab (GSQ-RCO), WaveCut, nokeep, Meta, Qwen, Mistral | Model checkpoints and quantized releases | Used as published, under their own licenses |
| NBV | Expert residency, hybrid CPU/GPU inference, transport, quantization and speculative-decoding work integrated in `nbv-trunk` | NBV-specific / integrated |

Upstream contributors are credited in [CONTRIBUTORS.md](../../CONTRIBUTORS.md).

## Licenses

The engine is Apache-2.0 ([LICENSE](../../LICENSE)). Vendored libraries keep their own notices under
[`third_party/`](../../third_party). Ported MIT code keeps its attribution in the source. Model
weights are not part of the repository and carry their publishers' licenses, for example the
Mistral 5 Ecosystem Open-Weight License for Mistral 5 Nano and NemoChonk, and Apache-2.0 for Qwen4
and related releases.

[Back to the NBV overview](../../README.md)
