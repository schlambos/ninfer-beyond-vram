# Numerical fidelity

NInfer - Beyond VRAM (NBV) measures quality against a named reference so that a speedup does not
hide a loss. A result is only as good as its reference: agreement with a quantized reference shows
how close two builds are, not how close either is to the original model.

## Kinds of check

| Check | What it shows |
|---|---|
| Bit-exact comparison | A lossless change kept every output bit or token |
| Perplexity on fixed text | Average prediction quality; small changes are hard to interpret alone |
| Teacher-forced first-choice agreement | At each reference position, does the test build choose the same next token? |
| Task / behavior gates | Whether answers are correct on a fixed set (for example a 24-item behavior gate) |

## How NBV applies them

- **Lossless changes** (transport codecs, kernel refactors, scheduling) are checked for bit-exact
  outputs or identical greedy decisions where the test harness covers them.
- **Lossy quantization choices** are measured against a stated reference and reported as such.
- **Speculative decoding** in the proven configurations uses exact verification against the target
  model, so greedy outputs match plain decoding.
- **Tested configurations** in [benchmarks](../benchmarks.md) report quality gates where they were
  run (for example the contributor-tested 20/24 and 23/24 behavior gates).

## Caveats

- **Teacher forcing is not free generation.** First-choice agreement describes the scoring path,
  not generated answers.
- **Ties set a floor.** Values within one BF16 step of a tie can differ without any quality change.
- **Configurations must match.** Different prefill chunking or context windows can show false
  differences between builds.
- **Calibration and evaluation text should differ.** Held-out text is the meaningful measure.
- **The reference may itself be quantized.** Agreement with a quantized release does not establish
  fidelity to a BF16 original.

[Back to the NBV overview](../../../README.md)
