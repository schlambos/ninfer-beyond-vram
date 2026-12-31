# Quantization

Quantization stores weights with fewer bits and changes the model's numbers. NInfer - Beyond VRAM
(NBV) treats it separately from [lossless transport](weight-compression.md), which shrinks bytes in
flight without changing any value. Every lossy choice below was measured against a reference; see
[numerical fidelity](numerical-fidelity.md).

## Uniform formats from releases

Most artifacts use a published quantization as stored: MXFP4 experts in the NemoChonk releases,
Unsloth's UD3.5 IQ2_S and UD-Q4_K_XL GGUF mixes, and GSQ-RCO IQ3_XXS. These are uniform within the
release's own recipe; NBV did not re-derive them.

## Sensitivity-guided allocation

NBV spends more bits where measured error matters most. This is distinct from picking one uniform
format.

| Branch | What gets more precision | How it was chosen |
|---|---|---|
| `aw2-stq-graft` | Routed expert layers go back from STQ to the original MXFP4, ranked by routing-weighted OrbitQuant error per extra byte (`mix.py`); all 28 layers ended up MXFP4. Dense weights and the head go to six-bit STQ | Error per byte from a development routing profile, then agreement with a clean reference on held-out text |
| Hy4.1 Candidate D (local) | Per-layer STQ or Q4_K_M for gate/up and down projections | Chosen on held-out calibration text; quality then measured on separate fresh text |
| `exp/qwen4-g7-opt` | The output head and proposal head go from Q5_K to Q6_K using the release's own Q6_K bytes | Held-out logit comparison against a BF16 reference |
| Glimmer | Only the drafter is STQ (3/4-bit); target weights are the UD-Q4_K_XL release | Draft acceptance; the target is unchanged |

On `aw2-stq-graft`, five-bit dense weights differed from the source by about 4.1% relative Frobenius
error, and six-bit dense raised reference agreement from 95.81% to 96.68% at a cost of 3.1 tok/s.

## Load-time dense bits (`nemochonk-3090`)

`--dense-bits mixed` re-quantizes non-expert matrices from the artifact at load time into 32-weight
block rows: GDN mixers, sparse-attention indexers and the MTP linear stay 8-bit, the rest go 6-bit.
`--lm-head-q6` stores the output head at 6 bits (624 MiB instead of 1.2 GiB). This is lossy. On the
Preview MXFP8 artifact, wide perplexity on the project's `ppl_big.txt` gate was 4.998530 with these
settings.

## KV cache

NBV's branches use upstream's KV formats. `--kv-dtype rk4v4` was rejected on the RTX 3090 because
perplexity rose past the project's gate. The Qwen4 branches use INT8 KV.

[Back to the NBV overview](../../../README.md)
