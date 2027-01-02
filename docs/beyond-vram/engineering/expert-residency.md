# Expert residency

A mixture-of-experts layer routes each token to a few experts. When routed experts do not fit in
VRAM, NInfer - Beyond VRAM (NBV) decides which experts live in VRAM, which in pinned host RAM and
which are read from the artifact on NVMe, and when they move.

## Supported placements

- **`--expert-residency device`** keeps routed experts on the GPU.
- **`--expert-residency host`** keeps them in pinned host memory, with a persistent GPU expert cache
  sized by `--expert-cache-mib` (default `auto`) and a host cap set by `--expert-host-mib`.
- **`--expert-residency disk`** streams experts from the artifact file through the page cache or
  direct read paths, using a bounded GPU cache.

Related controls exposed by the engine include `--expert-dma-share` (GPU share of misses; the CPU
computes the rest), `--expert-cpu-threads`, `--expert-locked-mib`, `--expert-profile` /
`--expert-profile-out` (routing-count profiles that seed the cache), `--expert-mirror` for a second
disk copy, and `--expert-cache-adaptive` where supported. See `ninfer-serve --help` for the exact
option set and constraints for each family.

## How NBV uses the tiers

- **Pinned host tiers** hold the next-hottest experts beside a GPU expert cache, and profiles seed
  the cache from recorded routing counts.
- **KV memory and workspaces** are sized with the expert cache in mind: unused KV capacity or
  buffers can be lent to expert residency where the family supports it (`--kv-resident` controls
  how much KV stays in VRAM for Qwen4/Flash-Next-style sparse attention).
- **CPU and GPU share miss handling:** repeated misses can be computed on CPU threads while the GPU
  serves cached experts or handles copies; see [hybrid inference](hybrid-inference.md).
- **Dense models** use the same tiering idea for FFN matrices: whole matrices stay on the GPU while
  the rest are computed from pinned host memory (for example `--host-layers-from` and
  `--tensor-residency` for Muse Glimmer).

[Back to the NBV overview](../../../README.md)
