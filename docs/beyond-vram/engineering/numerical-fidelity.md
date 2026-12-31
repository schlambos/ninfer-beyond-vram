# Numerical fidelity

NInfer - Beyond VRAM (NBV) measures quality against a named reference so that a speedup does not hide
a loss. A result is only as good as its reference: agreement with a quantized reference shows how
close two builds are, not how close either is to the original model.

## Kinds of check

| Check | What it shows | Where used |
|---|---|---|
| Bit-exact comparison | A lossless change kept every output bit | Kernel oracles, PAL codecs, Huffman FFN rows, RTX 4070 Laptop Qwen4 32-case mix, Glimmer greedy decisions |
| Perplexity on fixed text | Average prediction quality; small changes are hard to interpret alone | All branches |
| Teacher-forced first-choice agreement | At each position of a reference sequence, does the test build pick the same next token? | Unbound (clean MXFP4 reference), Hy4.1 Candidate D (Q4 reference), Xing4.1 (BF16 reference), Glimmer (exact-verification build) |
| Small task sets | Whether answers are right | Unbound (65 and 86 questions), Hy4.1 (28 questions), Qwen4 (9 practical checks) |

## Things the measurements taught

- **Teacher forcing is not free generation.** On the Unbound branch the decoder differed from the
  teacher-forced first choice at 6 to 13 of 299 generated positions, with or without CPU expert
  products. Agreement figures describe the scoring path.
- **Ties set a floor.** With BF16 log-probabilities, about 2.7% of positions lie within one BF16 step
  of a tie and agree about half the time, roughly 1.3 points of disagreement that no weight change
  removes.
- **Configurations must match.** An earlier Glimmer comparison showed a false similarity loss because
  the two builds used different prefill chunking. With matched settings, 1,500 of 1,500 logit rows
  were byte-identical.
- **Calibration and evaluation text must differ.** Hy4.1 Candidate D measured +5.01% perplexity on
  text that overlapped its calibration material and +2.23% on fresh text.
- **Agreement is not intelligence retained.** 97.35% agreement with a Q4 reference does not mean 97%
  of Q4's capability; Candidate D still scored 9 against Q4's 11 of 28 on practical questions.
- **The reference may itself be quantized.** Unbound's reference is the MXFP4 release, and Hy4.1's is
  Q4_K_M. Neither establishes fidelity to the BF16 original.

## Per-branch results

Quality figures are in each model guide: [NemoChonk](../models/nemochonk.md),
[Qwen4](../models/qwen4.md), [Glimmer](../models/glimmer.md#quality), [Hy4.1](../models/hy41.md),
[Xing4.1](../models/xing41.md).

[Back to the NBV overview](../../../README.md)
