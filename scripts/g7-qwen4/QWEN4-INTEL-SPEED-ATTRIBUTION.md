# Qwen4 intelligence/speed attribution

Scope: the engineered Qwen4 work based on `2fa97b162818df4715facc07e84d42ef6028671b` on G7's `exp/qwen4-g7-opt` branch. Donor branches and machines other than G7 were reference only. No other fleet host was used for execution, downloads, reference generation, or source inspection.

Existing author and license notices in the donor files are retained. This document does not relicense donor code.

## Source lineages inspected

| Lineage | Actual commits and files inspected | Use in this work |
|---|---|---|
| G7 Qwen4 | `e392c3257`, `637672d55`, `b687f484d`, `ea961114c`, `92e22f847`, `86e04a756`; `src/models/qwen4_exp/`, `src/ops/linear/gguf/`, `src/runtime/engine/qwen4_exp_core.cpp`, `bench/ops/gguf_dense_vec/` | Existing MTP, MoE/HC, cache, Q6KProxyHead, Turing MMA, conversion, and dense-vector benchmark mechanisms. Proposal-only storage, full-target MTP policy, and measured schedule selection were adapted here. |
| AW2 / `alienware-4070-qwen4` | `dbb508458`, `8a4361b40`, `43e8d48b0`; corresponding Qwen4 executor, GGUF, proxy, and cache diffs | Reference for mechanisms already present in G7. No AW2 execution or deployment. |
| Upstream `iamwavecut/ninfer-all` | `82ccbef58`, `a04461f5f`, `2e875f4b9`, `be543ccd8`; BF16 matrices, wide verification, proposal rows, asynchronous expert-miss handling | BF16 reference support, proposal-row behavior, and existing asynchronous paths were inspected. Existing equivalent mechanisms were retained rather than rewritten. |
| Sluice / `thehun927/cascade-sm86` | `1f8c3db296`, `b8c7e7b`, `ddf6a09`, `1a2d658`, `8b05aa6ca`; engine cache, copies, pinned memory, and asynchronous fills | Cache/copy concepts were compared with G7. sm_86 model-specific BF16/router/MoE kernels were rejected for this sm_75 target. |
| AW1 / `alienware-4070` and Glimmer | `76ea7108b`, `efa7bdd0c`; `src/models/muse_glimmer/ffn_codec.h`, `host_rows.cpp`, `executor.cpp` | Compact FFN transport and gate/down overlap were inspected and rejected as Muse/Q4_K HostRows-specific mechanisms. |
| Prior schllm / Hy4.1 work | `fcd190017`, `0bd9d88fd`; `src/core/expert_delivery.cu`, `host_expert_cache.cpp`, `src/models/hy4_flash/dfly21.cpp` | STQ, HostTier, and DFly were inspected and rejected for this target. Final source `1b4b29d1b` was unavailable locally and schllm was not contacted. |
| Mac combined branch | `854fc8542`, `b67428e1c`, `82a289f46`, `e57a80e3c`, `d975ff704`; artifact packing, `simdump.py`/`simcmp.py`, `stq-frontier/mix.py`, and route tests | Repacking, evaluation, and cooperative-test patterns were adapted. The divergent expert/SequenceCore rewrite was not deployed. |
| Basalt-Ada | `71f3577`; `include/basalt/kernels/head_proxy.cuh`, `q6k_vhead.hpp`, `src/kernels/cuda/q6k_vhead.cu` | Existing Q6KProxyHead author attribution was preserved. Basalt's threshold/softmax path was not assumed identical to NInfer's top-R/floor implementation. |
| llama.cpp | `c7997d43a890`; `ggml/src/ggml-quants.c` and CUDA conversion paths | Q5_K/Q6_K format behavior was inspected. Stored Unsloth donor blocks were copied directly, without expanding low-bit values or re-quantizing them. |

## Research and references

- ARCHead, arXiv `2608.02703`: activation-metric head-error motivation only. No GitHub implementation was inspected or ported.
- Approximate Speculative Decoding, arXiv `2608.03447v1`: relaxed acceptance was rejected; no lenient acceptance or shorter-reasoning mechanism was added.
- DSpruce `2612.25909`: the paper fetch failed, so no claim is made from its contents.
- Stock model provenance: `Qwen/Qwen4-35B-A3B` revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` and `unsloth/Qwen4-35B-A3B-GGUF` revision `b068eeccbecff93347583944ec4d42bca763b8ce`. The selected Q6_K head bytes are identical across the inspected same-release IQ2_XS, IQ3_XXS, and Q2_K_XL donors.

Detailed inspection notes and measured dispositions are retained outside the commit in `/home/matt/ninfer-lab/evidence/qwen4-intel-speed-20261230/donor-inspection.md` and `donor-dispositions.md`. Raw evidence, model weights, binaries, credentials, and unrelated edits are intentionally excluded from this commit.
