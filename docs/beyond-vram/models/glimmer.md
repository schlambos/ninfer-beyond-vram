# Muse Glimmer 1.5 30B on NBV

Muse Glimmer 1.5 30B (Meta, dense, 30B parameters, Apache-2.0) is compiled in `nbv-trunk` under
the `muse_glimmer` family. The engine's dense placement controls include `--host-layers-from` and
`--tensor-residency`, which keep selected FFN matrices or layers in pinned host memory beside the
GPU-resident attention, head and drafter.

**Status:** compiled in `nbv-trunk`. NBV has no live-verified trunk speed claim for Muse Glimmer
on the unified trunk; earlier experimental results were measured on separate pre-trunk builds and
are not claimed here. The upstream [Muse Glimmer guide](../../muse-glimmer.md) documents the model,
artifacts and options.

Weights and artifacts follow their publishers' licenses; ready NVFP4/STQ artifacts and companion
drafters are published on Hugging Face (see the upstream guide).

[Back to the NBV overview](../../../README.md)
