# EXL3 mul1 kernel port — attribution

The files in this directory and `../exl3_moe.cu` adapt the EXL3 routed-expert kernels of
[Basalt-4090](https://github.com/gdwrd/Basalt-4090) (`src/kernels/cuda/exl3_*.cu*`, MIT License),
which implement the EXL3 `mul1` trellis layout, codebook and tile order of
[ExLlamaV3](https://github.com/turboderp-org/exllamav3) (commit bd1f519172406a9560bd5c90e61000691bb69a07,
MIT License, Copyright (c) 2025 Turboderp). Changes for NInfer: three per-matrix expert banks
(`[codes|suh|svh]` per gate/up/down instead of one combined blob), BF16 token activations, plain
launches on sm_86 (programmatic dependent launch is sm_90+), our routing bounds/sorted/active arrays,
and EXL3 rates 3.0/3.5/4.0 bpw.

`exl3_dequant.cuh` ports Basalt-4090's FP16 dequantizer (`src/kernels/cuda/exl3_dequant.cuh`, MIT) for dual-stream overlapped prefill cuBLAS FP16 Tensor Core GEMMs.
