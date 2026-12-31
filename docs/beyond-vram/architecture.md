# NBV architecture

NInfer - Beyond VRAM (NBV) does not replace the upstream engine. It keeps NInfer-all's model
families, `.ninfer` artifacts, converter, executors and HTTP server, and changes the parts that decide
where weights live and how they reach the arithmetic. For the upstream design, read
[engine architecture](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/maintainer/engine-architecture.md).

## Three memory tiers

| Tier | Holds | Moves to the GPU by |
|---|---|---|
| VRAM | Dense trunk weights, KV cache, a cache of experts or FFN matrices, workspaces | Already there |
| Pinned system RAM | Colder experts or FFN rows, sometimes the token embedding and context snapshots | PCIe copy, or the CPU computes the product itself |
| NVMe (the artifact file) | Everything not cached above | File read into a staging buffer, then PCIe |

The engine sizes each tier at startup from measured free memory. NBV's work is mostly in four places:

1. **Placement.** Which experts or matrices stay in VRAM, which in RAM, and when to swap them.
   See [expert residency](engineering/expert-residency.md).
2. **Who computes a miss.** A CPU product from pinned RAM can be cheaper than a PCIe copy, depending
   on the card's link, the CPU and the batch width. See [hybrid inference](engineering/hybrid-inference.md).
3. **How many bytes move.** Lossless codecs shrink transfers without changing results; lossy formats
   shrink the model. NBV keeps these apart. See [weight compression](engineering/weight-compression.md)
   and [quantization](engineering/quantization.md).
4. **How many tokens each pass yields.** Draft models, MTP heads and n-gram lookup let one verification
   pass commit several tokens. See [speculative decoding](engineering/speculative-decoding.md).

## Architecture-specific CUDA work

| Branch | Target | Examples |
|---|---|---|
| `nemochonk-3090` | `sm_86` | Aligned 32-bit 6-bit unpacks with `__funnelshift_r`; a 64-thread sparse narrow expert kernel with streaming loads; smaller grouped MXFP4 prefill tiles (three resident blocks per SM); a one-barrier warp-local top-10 router; attention accumulators split to fit three blocks per SM |
| `aw2-qwen4-max-throughput` | `sm_89` | Occupancy-aware MoE down-row decode kernels; a Q6_K proxy LM head on INT8 tensor cores with exact Q6_K rescoring (adapted from Basalt-Ada); zero-shared-memory hyper-connection mixing |
| `exp/qwen4-g7-opt` | `sm_75` | The proxy head's `m16n8k32` INT8 MMA replaced with four `m8n8k16` steps; the `sm_89` MoE down-row kernel enabled on Turing; measured per-width schedules |
| `glimmer-aw1-ada-native` | `sm_89` | Restoration of compact FFN rows overlapped with the down projection; stream waits on host-row readiness with `cuStreamWaitValue32` instead of a polling kernel |

Each branch keeps the other architectures' upstream paths. A branch's kernels are tuned and verified
on its own card only.

## Single-device scope

Every NBV result runs on one GPU in one machine. NBV has not added multi-host execution. Upstream's
multi-GPU pipeline and tensor-parallel paths are inherited unchanged and were not tested by NBV.

## Lineage and credit

NBV distinguishes three kinds of code. **Inherited:** unchanged upstream work. **Adapted:** code
ported from another project and changed for a model or card, with the source named in the commit
and usually in a source comment. **NBV-specific:** written for NBV where no donor existed.

| Source | What NBV uses | Where |
|---|---|---|
| [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0) | The whole engine. `nemochonk-3090` forks at `b037463c9` (release `2026-12-18.8`); `exp/qwen4-g7-opt` and `aw2-qwen4-max-throughput` at `3b73fee31`; `glimmer-aw1-ada-native` and `aw2-stq-graft` at `411d171a0`. Upstream PRs were backported in sync passes listed in [NemoChonk branches](models/nemochonk.md#repository-branches) | Inherited |
| [Neroued/ninfer](https://github.com/Neroued/ninfer) and the NInfer-3090 line | Upstream's origin | Inherited through upstream; see [CONTRIBUTORS.md](../../CONTRIBUTORS.md) |
| [iamwavecut/OrbitQuant](https://github.com/iamwavecut/OrbitQuant) (Apache-2.0) | STQ tile formats and rotations, vendored as `third_party/orbitquant_stq` by upstream | Inherited; NBV adds STQ HostRows on the Glimmer branch (`214b66bf1`) and mixed STQ/MXFP4 expert dispatch on `aw2-stq-graft` (`f5d666600`) |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) PR #3932 by Orolol (MIT) | Cross-tokenizer Engram graft for Mistral 5 | Adapted: `89cfcefcf`, then CUDA graphs in `d0d20224e`; ported to STQ in `1b7470b71` |
| [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | Q6_K proxy head (`7b1d1064f7`), IQ vector-dot and Q8_0 MMA patterns (`6ba3be40`), NVFP4 CPU rows (`349ca9f7`) | Adapted: `8a4361b40`, `ea961114c`, `960917414` |
| [BenjaminBilbro/Flashbang](https://github.com/BenjaminBilbro/Flashbang) | `sm_86` workspace aliasing, FP8 attention shared-memory compaction, fused GDP convolution, tensor-core WY GDP, deeper expert prefetch ring, fused MTP projections | Adapted on `opt/flashbang-ports-3090` (`df65dd66d`), merged into `nemochonk-3090` |
| [thehun927/cascade-sm86](https://github.com/thehun927/cascade-sm86) (Sluice, Apache-2.0) | CPU worker chunk stealing, end-of-token round pacing, LRFU cache measurements (`8b05aa6ca`, `1f8c3db`) | Adapted in CPU-miss promotion (`e336bd3ec`, `be543ccd8`), `960917414`, and the split options on `exp/qwen4-g7-opt` (`a689f2979`, `0858197c2`) |
| [ValerioDolci/capy-flash](https://github.com/ValerioDolci/capy-flash) | Continuation-aware expert residency and lent-bank refill (`9a871e94`) | Adapted: `b687f484d` on `exp/qwen4-g7-opt` |
| Unsloth, ISTA-DASLab (GSQ-RCO), WaveCut, nokeep, Meta, Qwen, Mistral | Model checkpoints and quantized releases | Used as published, under their own licenses |
| NBV | FXS exclusive swap (`69d3f5da8`), PAL1/PAL2 scale codecs (`f00254251`), expert locking (`f19a485ec`), load-time dense bits (`3b5e0162b`), fixed-VA workspace loans (`6cd90e40b`), CPU-miss promotion (`f70093802`), Huffman FFN transport and lenient acceptance on Glimmer (`76ea7108b`, `344d43b12`, `2aa90c61e`), `sm_89` VRAM reclamation and commit-stream overlap (`8a4361b40`), Turing proxy head (`ea961114c`), proposal-only proxy policy (`22bca9292`) | NBV-specific |

Per-branch donor inventories with dispositions:
[`QWEN4-INTEL-SPEED-ATTRIBUTION.md`](https://github.com/schlambos/ninfer-beyond-vram/blob/exp/qwen4-g7-opt/scripts/g7-qwen4/QWEN4-INTEL-SPEED-ATTRIBUTION.md)
on `exp/qwen4-g7-opt`, and the [Unbound quality notes](https://github.com/schlambos/ninfer-beyond-vram/blob/aw2-stq-graft/scripts/aw2-nemochonk/quality/NOTES.md#donor-inventory-local-material-only)
on `aw2-stq-graft`. Upstream contributors are credited in [CONTRIBUTORS.md](../../CONTRIBUTORS.md).

## Licenses

The engine is Apache-2.0 ([LICENSE](../../LICENSE)). Vendored libraries keep their own notices under
[`third_party/`](../../third_party). Ported MIT code keeps its attribution in the source. Model
weights are not part of the repository and carry their publishers' licenses, for example the
Mistral 5 Ecosystem Open-Weight License for Nano and Unbound, and Apache-2.0 for Qwen4 and
Muse Glimmer 1.5.

[Back to the NBV overview](../../README.md)
