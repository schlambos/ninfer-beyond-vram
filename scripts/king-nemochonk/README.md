# KING (RTX 3070 8 GB sm_86 + Ryzen 7 7800X3D AVX-512): NemoChonk Nano 95B-A7B Unbound (`dense6`)

Validation, portability fixes, AVX-512 CPU expert optimizations, and single-pass `dense6` conversion
for running NemoChonk Nano 95B-A7B Unbound on an 8 GB desktop Ampere GPU with 64 GB DDR5 RAM.

## Hardware

- **GPU:** NVIDIA GeForce RTX 3070 (`8,192 MiB`, `sm_86`, 46 SMs, `448 GB/s` GDDR6, PCIe Gen 4 x16, CUDA `13.5.79`, driver `620.85.02`, running at `P2 6801 MHz`)
- **CPU:** AMD Ryzen 7 7800X3D (8C/16T Zen 4, native AVX-512 + EVEX `avx512_vnni`, **no** VEX `avx_vnni`)
- **RAM / Storage:** `61.9 GiB` DDR5, NVMe SSD (`~4.8 GiB/s` load)

## What `exp/nemo-king` Adds

1. **Zen 4 STQ `SIGILL` fix (`src/ops/moe_experts/stq_expert_cpu.cpp`):**
   `sums_of()` previously dispatched `sums_avx_vnni()` (`-mavxvnni`, VEX `vpdpbusd`) when `backend == GgufCpuBackend::Avx512Vnni`. Zen 4 only implements EVEX `avx512_vnni`, crashing with `SIGILL` whenever STQ CPU experts ran with `tokens >= 4`. Gating strictly on `GgufCpuBackend::AvxVnni` fixes the crash cleanly.
2. **Runtime SM count in STQ streaming up-projection (`src/ops/moe_experts/stq_decode.cu`):**
   Replaces hardcoded `dim3(82)` (RTX 3090 SM count) with a cached per-device `cudaDevAttrMultiProcessorCount` query so smaller GPUs (46-SM RTX 3070, 36-SM RTX 4070 Laptop) are not oversubscribed.
3. **AVX-512 multi-row `w1` & fused multi-column `ColumnTiles` `w2` (`src/models/mistral5/cpu_rows_avx512.cpp`):**
   Extends the Jan 1 AVX2 `cpu_rows_avx2.cpp` optimizations to AVX-512 (`Avx512Vnni`):
   - `single()`: 4-row-per-pass `w1` decode reusing activation loads across 4 rows within 32 ZMM registers (with a 1 KiB `constexpr` `kBlockScales` LUT).
   - `run<2..4>()`: 2-row-per-pass `w1` decode for MTP / multi-token verification.
   - `tiles_fused<2..4>()`: single-sweep fused sparse `ColumnTiles` `w2` reading and decoding shared active columns from RAM once across all `C = 2..4` tokens, with stack-allocated active masks (eliminating per-task `std::vector` heap allocations) and 16-lane `to_bf16_512()`.
4. **Parameterized single-pass Unbound `dense6` converter (`convert_unbound_dense6.py`):**
   Produces the exact `1,435`-object `dense6.ninfer` (`51.30 GiB`, `mean_rel_err ≈ 0.000314` across all 321 STQ6 matrices) directly from Preview `STQ-3bit` + Unbound `MXFP4` in ~10.5 min on an RTX 3070, without writing an intermediate 36 GiB copy or re-encoding the 2,333 experts overwritten by `dense6:28`.

## Verification

### Unit Tests (Bit-Exact GPU & Scalar Oracles)
- Exhaustive AVX-512 vs scalar check (`cpu_rows` + `cpu_tiles`, `C = 1, 2, 3, 4`, `activate = false/true`, edge E8M0 scale bytes `0, 1, 113, 114, 140, 141`): **100% bit-exact (`memcmp == 0`)**
- `ninfer_mistral5_stq_experts_test`: **PASS (`rc=0`)**
- `ninfer_mistral5_kernels_test` (full Nano + Flash GPU vs CPU bit-exact oracle): **PASS (`rc=0`)**

### Controlled A/B: `cpu_rows_avx512.cpp` on `nbv-trunk` (`dense6.ninfer`, `chunk=1024`)
Same `nbv-trunk` build (`5caa936a0` before vs after `cpu_rows_avx512.cpp`), idle CPU/GPU, `NINFER_NANO_ONE_BANK=1`, `--no-prefix-reuse`. **100% bit-exact SHA-256 parity across all 22 benchmark cells:**

| Session | Benchmark | Baseline (`nbv-trunk`) | + AVX-512 opt | Delta | SHA-256 Parity |
|---|---|---:|---:|---:|:---:|
| **`mtp128k_cpu`** (`--expert-dma-share 0`, C=1..3) | `4k` | 57.65 tok/s | **63.64 tok/s** | **+10.38%** | Exact (`ab7d25ecca6c`) |
| `mtp128k_cpu` | `code_edit` | 56.10 tok/s | **61.71 tok/s** | **+10.00%** | Exact (`2d744282d1be`) |
| `mtp128k_cpu` | `neutral_prose` | 58.13 tok/s | **63.54 tok/s** | **+9.31%** | Exact (`34457d077f32`) |
| **`plain256k_cpu`** (`--expert-dma-share 0`, C=1) | `4k` | 63.79 tok/s | **67.39 tok/s** | **+5.64%** | Exact (`ab7d25ecca6c`) |
| `plain256k_cpu` | `code_edit` | 57.63 tok/s | **62.64 tok/s** | **+8.68%** | Exact (`2d744282d1be`) |
| `plain256k_cpu` | `neutral_prose` | 63.47 tok/s | **69.42 tok/s** | **+9.37%** | Exact (`34457d077f32`) |
| **`mtp128k_auto`** (`131072` ctx, `--spec mtp --draft-tokens 2`) | `4k` | 75.34 tok/s | **79.25 tok/s** | **+5.18%** | Exact (`ab7d25ecca6c`) |
| `mtp128k_auto` | `code_edit` | 77.89 tok/s | 75.06 tok/s | -3.63%* | Exact (`2d744282d1be`) |
| `mtp128k_auto` | `neutral_prose` | 67.27 tok/s | **70.40 tok/s** | **+4.65%** | Exact (`34457d077f32`) |
| `mtp128k_auto` | `bench_quick` (mean of 5 medians) | 64.62 tok/s | **73.75 tok/s** | **+14.13%** | Exact (all 5) |
| **`plain256k_auto`** (`262144` ctx, `--spec none`) | `4k` | 65.36 tok/s | **71.44 tok/s** | **+9.30%** | Exact (`ab7d25ecca6c`) |
| `plain256k_auto` | `code_edit` | 64.45 tok/s | **65.36 tok/s** | **+1.41%** | Exact (`2d744282d1be`) |
| `plain256k_auto` | `neutral_prose` | 70.10 tok/s | **70.18 tok/s** | **+0.12%** | Exact (`34457d077f32`) |
| `plain256k_auto` | `bench_quick` (mean of 5 medians) | 66.54 tok/s | **72.71 tok/s** | **+9.26%** | Exact (all 5) |

<sub>*`auto` mode dynamically adjusts the CPU/GPU DMA split per turn; in deterministic `--expert-dma-share 0` (`mtp128k_cpu`), `code_edit` improves `+10.00%` (`56.10 → 61.71 tok/s`).</sub>

### 8 GB Desktop Tuning Notes (Without Engram Graft)
- **`--prefill-chunk 1024`** (vs AW2's `256` with the 338 MiB Engram graft): lifts `32k` prefill **2.74×** (`222.6 → 610.5 tok/s`, TTFT `145s → 48s`) with negligible decode cost (`71.86 → 71.66 tok/s`), keeping full `262,144` context on 8 GB VRAM (`62.35 tok/s` @ `256k`, `613.4 tok/s` prefill).
- **Zero-VRAM 49k shortlist MTP (`--spec mtp --draft-tokens 2`) fits on 8 GB at `131,072` context:** `1,214–1,252 MiB` expert cache, **100% bit-exact SHA-256 parity** against `--spec none` across `4k`, `32k`, `doc_130kb`, `code_edit`, `neutral_prose`, and `128k` (`78–82 tok/s` typical, up to `90.0 tok/s` on `code_edit` with `--lookup-ngram 8`).
- **24-task behavior & hallucination gate:** `23/24 PASS` (`0` hallucinations on Track A, `6/6` needle recall through `128k`, `8/8` Python/reasoning/JSON/tool-calling/abstention) with `thinking_budget=4` on non-thinking tasks, and passes `D_mt_constraint_2` under natural low-effort thinking.

## Quick Usage

```bash
# 1. Build dense6.ninfer in a single pass (requires Python env with torch + orbitquant)
python3 scripts/king-nemochonk/convert_unbound_dense6.py \
  --stq /path/to/Mistral-5-Nano-95B-A7B-Preview-STQ-3bit.ninfer \
  --unbound /path/to/Mistral-5-Nano-95B-A7B-Unbound-MXFP4.ninfer \
  --out /path/to/dense6.ninfer

# 2. Serve on 8 GB VRAM (128k + MTP default, or pass plain256k for 256k context)
NINFER_BIN=/path/to/ninfer-serve MODEL=/path/to/dense6.ninfer \
  scripts/king-nemochonk/serve-king-nemochonk.sh mtp128k
```
