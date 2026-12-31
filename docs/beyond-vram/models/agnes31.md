# Agnes 3.1 on NBV

Agnes 3.1 Flash and Agnes 3.1 Pro are **in development** in NInfer - Beyond VRAM (NBV). There is no
branch, build, artifact or measurement to use yet, and no release date.

## What is known

[Agnes 3.1 Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) (Apache-2.0) is derived from
Qwen4-35B-A3B. It uses the same `qwen4_exp` mathematics with renamed configuration fields and 48
layers instead of 40: layers 16–19 are repeated three times, with residual damping folded into the
output projections of each copy. Tensor shapes match Qwen4's, so the Qwen4 branches are the starting
point. The release has BF16 weights only.

Feasibility work identified what a port needs:

- Converter support for Agnes's architecture, model-type and layer-type names.
- A new low-bit quantization. Qwen4's GGUFs cannot be reused because every weight differs.
- New route and device profiles for 48 layers.
- Optionally, storing the repeated block once and sharing its expert cache while keeping each visit's
  KV and recurrent state separate.

Agnes ships Qwen4's MTP block unchanged on a retrained trunk and head, so draft acceptance, and
therefore speed, is unknown until measured.

Agnes 3.1 Pro is a larger model with 56 routed MoE layers and no MTP weights. Its feasibility review
found the Qwen4-Exp path sufficient for the ordinary model, with delivery, YaRN context handling,
frontend support and storage as the open work.

[Back to the NBV overview](../../../README.md)
