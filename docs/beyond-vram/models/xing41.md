# Xing4.1 Flash on NBV

Xing4.1 Flash (XingChen-AGI) is a MoE model with three dense layers followed by MoE layers with 256
routed experts each, plus a shared path. The `xing4_1_flash` family, converter and kernels are
compiled in `nbv-trunk`.

**Status:** compiled in `nbv-trunk`; no live-verified trunk speed claim. Earlier work was a local
experiment on pre-trunk builds and is preserved in the `archive/*` tags. No public speed or quality
claim is made for the unified trunk. See the upstream conversion recipe list in
[model-conversion](../../model-conversion.md) for converter entry points.

[Back to the NBV overview](../../../README.md)
