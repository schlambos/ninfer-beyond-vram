# Hybrid CPU/GPU inference

When a weight is in pinned RAM, NInfer - Beyond VRAM (NBV) can either copy it to the GPU or let the
CPU compute the product where the weight already is. Which is cheaper depends on the PCIe link, the
CPU, the number of tokens in the call and the weight format. All of this runs on one machine.

## MoE expert misses

Upstream computes a share of a decode or verification call's host or disk expert misses on CPU
threads. NBV adds:

- **Modeled split between CPU and GPU.** `--expert-dma-share auto` splits each call's cache misses
  by measured CPU and bus speed; `--expert-cpu-threads N` sets the worker count.
- **CPU expert-row kernels** for the supported native formats (including AVX2 and AVX-VNNI paths),
  with results matching the GPU's arithmetic where the format guarantees it.
- **Cache and profile controls** that keep hotter experts on the GPU while CPU threads compute the
  colder misses, including `--expert-cache-adaptive` and routing profiles.

## Dense FFN rows on the CPU

Dense models can keep attention, the head and as many FFN matrices as free VRAM holds on the GPU and
compute the remaining FFN rows from pinned host memory (HostRows). Muse Glimmer exposes placement
controls such as `--host-layers-from` and `--tensor-residency`; the dense families share prefix and
memory machinery through the engine.

## What NBV does not do

NBV has not split a model across machines. Upstream's multi-GPU pipeline and tensor-parallel paths
are inherited, but NBV's proven configurations are single-GPU.

[Back to the NBV overview](../../../README.md)
