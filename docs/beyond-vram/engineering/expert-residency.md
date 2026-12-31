# Expert residency

A mixture-of-experts layer routes each token to a few of its experts. When the routed experts do not
fit in VRAM, NInfer - Beyond VRAM (NBV) decides which experts live in VRAM, which in pinned RAM and
which are read from the artifact on NVMe, and when they move. Upstream provides the host and disk
residency modes (`--expert-residency host|disk`) and an elastic device cache; see upstream's
[expert storage guide](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/expert-disk-reads.md).

## On `nemochonk-3090` (RTX 3090, 32 GB RAM)

| Mechanism | Flag | Commit | What it does |
|---|---|---|---|
| Disjoint pinning | default | `f19a485ec` | Pins host experts in routing-profile order and skips the ones expected in VRAM, so RAM holds the next-hottest tier instead of duplicates |
| Hot-expert lock | `--expert-lock` | `f19a485ec` | Pins profile-hot VRAM experts that have no RAM copy. Cut short-benchmark NVMe reads from 157–208 GiB to 8.4–10.6 GiB |
| FXS exclusive swap | `--expert-fxs` | `69d3f5da8` | One exclusive cache across VRAM and RAM: a miss copies in over PCIe while the evicted expert copies out on the idle downstream direction (22.52 GB/s measured full duplex). With 30 GiB of RAM, VRAM and RAM together hold all 14,336 experts at startup |
| CPU-miss promotion | default with FXS | `f70093802` | An expert that misses on the CPU three times enters VRAM through FXS admission. Counters halve every 128 decode passes. CPU routes per decode token fell from 29.78 to 17.75 |
| KV lending | `--expert-cache-adaptive` | `2c90f3bed`, upstream #977 | KV grows in 2 MiB pages beside the expert cache, so unused context memory holds experts |
| Workspace loans | default | `6cd90e40b`, `a2fe6867f` | Idle verification and logits buffers become prompt-span workspace at fixed virtual addresses, and spans borrow expert-cache memory, widening prompt spans from 10,240 to 110,592 tokens |

`--expert-fxs` and `--expert-lock` cannot be combined. FXS was measured on Linux; issue
[#3](https://github.com/schlambos/ninfer-beyond-vram/issues/3) reports slower long-context decode
with FXS under Windows WDDM.

## On the Qwen4 branches (8 GB and 6 GB)

- **VRAM reclamation (`8a4361b40`).** On the RTX 4070 Laptop, moving the token embedding and sequence
  snapshots to pinned RAM and shrinking workspaces raised the expert cache from 2,948 to 4,792 MiB
  (2,415 to 4,008 slots) and the cold hit rate from about 54% to 75.6%.
- **Continuation-aware residency (`b687f484d`, from capy-flash).** On the RTX 2060 branch, lent banks
  refill in most-recently-used order and a new prompt's admission is deferred, so the experts a
  conversation is using survive between turns.
- **Cost-aware CPU-miss fills (`be543ccd8`, `e336bd3ec`).** CPU-selected misses are served on the CPU
  immediately, and repeated misses are promoted with asynchronous copies instead of a forced floor.

## On `aw2-stq-graft`

The Unbound branch keeps all routed experts in their original MXFP4 form in pinned RAM and selects one
transfer bank (`NINFER_NANO_ONE_BANK=1`). Making the dense weights six-bit instead of five reduced the
expert cache from 1,860 to 1,368 MiB and the hit rate from 51.2% to 47.3%.

## Dense models

Muse Glimmer has no experts. Its equivalent is the set of FFN matrices kept on the GPU; see
[hybrid inference](hybrid-inference.md#dense-ffn-rows-on-the-cpu).

[Back to the NBV overview](../../../README.md)
