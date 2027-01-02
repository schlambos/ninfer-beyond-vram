# Hardware tested with NBV

NBV results come from four single-GPU Linux configurations. These are tested machines, not minimum
requirements. Inactive PCIe links report Gen1 for power saving; the link reaches the maximum shown
under load.

| Configuration | GPU & compute capability | VRAM | PCIe (max) | CPU (cores/threads, SIMD) | System RAM | Storage / key constraint |
|---|---|---|---|---|---|---|
| **Desktop — RTX 3090 24 GB** | NVIDIA RTX 3090, `sm_86` | 24 GB (24,576 MiB, 366 W limit) | Gen4 x16 | AMD Ryzen 9 3900X, 12C/24T, AVX2 | 64 GB DDR4-3000 (60.68 GiB usable) | Dual NVMe (SN850 + DRAM-less BG6; 11.12 GB/s measured concurrent ceiling); 60.7 GiB RAM sets the host tier. |
| **Desktop — RTX 3070 8 GB** *(contributor-tested)* | NVIDIA RTX 3070, `sm_86` | 8 GB | Gen4 x16 | AMD Ryzen 7 7800X3D, 8C/16T, Zen 4 AVX-512 | DDR5, ≥64 GB (exact capacity/speed unverified; 47.8 GiB peak host RSS observed on NemoChonk) | 8 GB VRAM; host RAM + NVMe expert residency; source storage configuration not recorded. |
| **Laptop — RTX 4070 Mobile 8 GB** | NVIDIA RTX 4070 Laptop, `sm_89` | 8 GB (8,188 MiB) | Gen4 x8 | Intel Core i9-14900HX, 8P+16E (24C/32T), AVX2 + AVX-VNNI + WAITPKG | 64 GB DDR5 (~61.2 GiB usable) | 8 GB VRAM and half-width PCIe Gen4 x8; NVMe-backed artifact. |
| **Laptop — RTX 2060 Mobile 6 GB** | NVIDIA RTX 2060 Mobile, `sm_75` | 6 GB (6,144 MiB, 80 W TGP) | Gen3 x8 wired (x16-capable slot) | Intel Core i7-10750H, 6C/12T, AVX2 | 32 GB DDR4 (~30.6 GiB usable) | 6 GB VRAM and PCIe Gen3 x8; NVMe-backed artifact. |

## What differs between the cards

- **Compute capability.** `sm_75`, `sm_86` and `sm_89` have different tensor-core instructions,
  shared-memory limits and cache sizes. Build with `CMAKE_CUDA_ARCHITECTURES` set for the card, or
  use a multi-architecture build. A `75` build targets Turing, `86` Ampere (and runs on Ada), and
  `89` Ada.
- **The binding resource differs.** On the RTX 3090, system RAM bounds how many experts remain in
  the host tier. On 8 GB laptops, VRAM and the x8 PCIe link bound miss service. On the RTX 2060,
  PCIe Gen3 x8 makes each expert transfer more expensive.
- **CPU features matter for hybrid execution.** CPU expert rows run on AVX2 (with AVX-VNNI / other
  CPU-specific paths where the family supports them). The i9-14900HX also has `WAITPKG`.

## Operating system and settings

- All tested builds and measurements are on Linux with CUDA 13.x toolkits.
- `LimitMEMLOCK=infinity` (or `ulimit -l unlimited`) is required for pinned host memory.
- NVIDIA persistence mode is recommended (`nvidia-smi -pm 1`).
- On hybrid CPU+GPU runs, the `performance` CPU governor is recommended.
- CUDA 13 and older CUDA 12 host libraries must not be mixed in one link: if the build links
  `libcudart.so.12` beside CUDA 13 headers, device properties are misread. Point CMake at the
  intended toolkit with `-DCMAKE_CUDA_COMPILER` / `-DCUDAToolkit_ROOT` and verify the linked
  libraries.

[Back to the NBV overview](../../README.md)
