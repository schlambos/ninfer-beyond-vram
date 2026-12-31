# Muse Glimmer 1.5 30B on NBV

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is Meta's dense
30-billion-parameter model (Apache-2.0). "1.5" is the version; 30B is the parameter count. It has 52
blocks of hidden width 6656 and ships a DFlash2 draft model. Upstream's guide is
[Muse Glimmer 1.5](https://github.com/schlambos/ninfer-beyond-vram/blob/glimmer-aw1-ada-native/docs/muse-glimmer.md).

| Branch | Card | Implementation |
|---|---|---|
| [`glimmer-aw1-ada-native`](https://github.com/schlambos/ninfer-beyond-vram/tree/glimmer-aw1-ada-native) | RTX 4070 Laptop 8 GB, i9-14900HX, 61 GiB RAM | `bc4d52dd5` |

The branch's newest upstream merge is `411d171a0`; the NBV Glimmer work runs from `cb039e262` to `bc4d52dd5`.

## The problem on 8 GB

The text model is about 15.7 GB in Unsloth's UD-Q4_K_XL. Glimmer is dense, so every token touches
every layer; there are no cold experts to leave behind. NBV keeps attention, the head and the drafter
on the GPU, keeps as many FFN matrices on the GPU as free VRAM allows, and computes the remaining FFN
rows on the CPU from pinned RAM (upstream's HostRows), with a small share of each host matrix's rows
done on the GPU during drafted rounds.

## What the branch changes

- **Compact FFN transport (`76ea7108b`, `efa7bdd0c`).** Lossless Huffman coding of the Q4_K FFN rows
  sent to the GPU cut transferred weight bytes 12.52% and raised GPU-resident FFN matrices from 33 to
  36. Every block restores byte for byte. Restoration of the next gate overlaps the down projection.
  Selected with `NINFER_FFN_TRANSPORT=huffman`.
- **VRAM fill and loans (`7984379df`, `344d43b12`).** Free VRAM is filled with whole FFN matrices
  automatically, idle KV staging is reclaimed, and an FFN device loan (`NINFER_FFN_LOAN_MIB`) grows
  and shrinks with the context.
- **CPU rows.** STQ HostRows with an AVX2 eight-column kernel (`214b66bf1`) and an L1-blocked K-tile
  loop (`80789f9b7`).
- **Stream waits (`bc4d52dd5`).** The GPU waits for CPU rows with `cuStreamWaitValue32` instead of a
  polling kernel. On this laptop the idle SM lets NVIDIA Dynamic Boost shift power to the card while
  the CPU computes. `NINFER_HANDSHAKE_STREAM_WAIT=0` restores the polling kernel.
- **Draft tree and acceptance (`5afea31e7`, `344d43b12`, `2aa90c61e`, `76ea7108b`).** A variable
  DFlash2 selector rank, an opt-in lenient acceptance rule, a per-request limit on substitutions and a
  suffix-aware path choice. See [quality](#quality).

## Artifact

UD-Q4_K_XL text weights from [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF),
converted to `.ninfer`, with a 3/4-bit STQ DFlash2 drafter (1,388 MiB) grafted in place of the 1,784 MiB
Q4_K drafter. The target weights and the drafter weights are separate; only the drafter is STQ. This
artifact is a local conversion and is not published. Example configurations for the RTX 4070 Laptop placements
are under
[`tests/models/muse_glimmer_aw1/`](https://github.com/schlambos/ninfer-beyond-vram/tree/glimmer-aw1-ada-native/tests/models/muse_glimmer_aw1).

The deployment used `--spec dflash2`, host embeddings and a 131,072-token context, with the
environment settings `NINFER_FFN_TRANSPORT=huffman`, `NINFER_FFN_COMPACT_GATES=1`,
`NINFER_FFN_LOAN_MIB=2020`, `NINFER_FFN_LOAN_MAX_POSITIONS=131072`, `NINFER_HOST_GPU_SHARE=0.09` and
`NINFER_SPEC_LENIENT_DELTA=2.10`.

## Results

On a 14-request replay, the sustained 1,024-token request generated 26.77 tok/s counting
model-generated tokens only, and 27.44 under the replay script's convention. See
[benchmarks](../benchmarks.md#muse-glimmer-15-30b-on-rtx-4070-laptop).

## Quality

**Lenient acceptance changes outputs by design.** With `NINFER_SPEC_LENIENT_DELTA=2.10`, a drafted
token within 2.10 softcapped logits of the target's first choice is accepted even when it is not the
first choice. A per-request limit (`NINFER_SPEC_MIN_TOP1_PCT`, 97% in the deployed configuration)
stops substitutions once a request's share of exact first choices would fall below it. This is not exact speculative verification. Without the variable,
verification is exact.

Measured on the replay against the exact-verification build, the earlier live configuration matched
98.49% of the reference's token decisions; `bc4d52dd5` measured 98.63% on its own, different token
histories, which does not show improved quality. Four-window WikiText perplexity was 6.815078 for
both, compared with 6.80292 before the STQ drafter and lenient acceptance. Activation sparsity was
tried and rejected: skipping 19.9% of FFN channels lowered agreement to 94.41% and raised perplexity
to 7.78.

Known open behaviour: on one saved multi-tool request the first tool turn returned only one of two
tool calls, with a malformed-markup warning at the output limit. It was seen before this build too.

[Back to the NBV overview](../../../README.md)
