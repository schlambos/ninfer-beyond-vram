# Quantization

Quantization stores weights with fewer bits and changes the model's numbers. NInfer - Beyond VRAM
(NBV) treats it separately from [lossless transport](weight-compression.md), which shrinks bytes in
flight without changing any value. Lossy choices are documented with the reference they were
measured against; see [numerical fidelity](numerical-fidelity.md).

## Native formats

NBV's unified trunk has kernels and converters for:

- **EXL3** low-bit experts (including mixed EXL3/STQ artifacts and layer deduplication).
- **OrbitQuant STQ** dense and routed-expert matrices, used in several proven configurations
  (for example STQ6 dense weights beside MXFP4 routed experts, and Mixed STQ Agnes artifacts).
- **MXFP4** expert weights and scale formats.
- **GGUF / IQ** blocks, including IQ4_XS and other ggml quant levels, with the engine keeping the
  stored blocks where possible.

## Sensitivity-guided allocation

NBV uses mixed-precision artifacts where a single uniform format trades away too much quality:
higher-precision formats are kept for the matrices or layers where measured error matters most
(for example dense weights and heads at six-bit STQ beside four-bit routed experts, or per-layer
mixed STQ / original-format experts). Choices are evaluated against a named reference on held-out
text; see [numerical fidelity](numerical-fidelity.md).

## Runtime precision options

The engine also exposes load-time and run-time precision controls such as `--lm-head-q4`,
`--lm-head-q6`, `--embedding-q4`, `--embedding-q6`, `--kv-dtype`, `--qsa-indexer-dtype` and
`--fast-prefill`. These are lossy where they change stored values or routes; some are opt-in and
off by default. Check `ninfer-serve --help` and the quality notes in the model guides before enabling
them.

[Back to the NBV overview](../../../README.md)
