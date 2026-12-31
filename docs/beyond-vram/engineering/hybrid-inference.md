# Hybrid CPU/GPU inference

When a weight is in pinned RAM, NInfer - Beyond VRAM (NBV) can either copy it to the GPU or let the
CPU compute the product where the weight already is. Which is cheaper depends on the PCIe link, the
CPU, the number of tokens in the call and the weight format. All of this runs on one machine.

## MoE expert misses

Upstream computes a share of a decode call's host or disk expert misses on CPU threads, bit for bit
as the GPU would (`--expert-dma-share`). NBV's changes:

- **Faster CPU rows (`nemochonk-3090`).** AVX2 MXFP4 rows use a `vpshufb` signed-integer table, a
  deferred block scale and prefetching while keeping the GPU's four-accumulator reduction, so results
  stay identical. Spinning pools wait with `_mm_pause()` before sleeping, and DMA and CPU reads are
  batched into one file-read call.
- **Pricing the split (`a689f2979`, `exp/qwen4-g7-opt`).** On PCIe 3.0 x8 a one-token call has a few
  CPU misses that cost less than one copy. The split now prices copies by what they cost the call and
  probes by call width. Pacing rules come from Sluice (`thehun927/cascade-sm86`).
- **CPU and DMA together (`aw2-stq-graft`).** Replacing 3-bit STQ experts with the original MXFP4
  experts made CPU products cheap, and the adaptive split moved many misses there: CPU routes rose
  from 176,442 to 494,540 while GPU transfers fell 42%, and decode was faster despite a lower cache
  hit rate.

On `aw2-stq-graft`, computing every miss on the GPU instead changed one scored position in
23,437, so the CPU path is not a measured source of quality loss there.

## Dense FFN rows on the CPU

Muse Glimmer 1.5 30B (`glimmer-aw1-ada-native`) is dense. Attention, the head and the drafter stay on
the GPU, plus as many whole FFN matrices as free VRAM holds. The CPU computes the rest of the FFN rows
from pinned RAM (HostRows); during drafted rounds the GPU takes a small share of each host matrix's
rows (`NINFER_HOST_GPU_SHARE`). Prompt passes stream host FFNs through a device ring instead.

NBV's Glimmer changes:

- **Stream waits (`bc4d52dd5`).** A captured CUDA graph waits for CPU rows with `cuStreamWaitValue32`
  on a mailbox word instead of a kernel that spins on it. On the RTX 4070 Laptop this let NVIDIA
  Dynamic Boost give the GPU more power while the CPU worked; sustained decode rose from 24.58 to
  26.77 generated tok/s with identical greedy decisions.
- **Less data per token.** Huffman-coded FFN transfers and overlapped gate restoration; see
  [weight compression](weight-compression.md#lossless-ffn-transport-glimmer).
- **CPU kernels.** STQ HostRows with an AVX2 eight-column kernel and an L1-blocked K-tile loop.

An FMA variant of the CPU kernels was not adopted: it disagreed with 23 of 1,578 recorded greedy
choices, against 1 without it.

## What NBV does not do

NBV has not split a model across machines. Upstream's multi-GPU pipeline and tensor parallelism are
inherited but were not tested by NBV.

[Back to the NBV overview](../../../README.md)
