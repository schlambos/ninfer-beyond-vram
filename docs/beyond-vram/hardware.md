# Hardware tested with NBV

NInfer - Beyond VRAM (NBV) results come from four single-GPU Linux machines. These are tested
configurations, not minimum requirements. Upstream NInfer-all supports a wider range of GPUs; see
its [supported GPUs](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/gpus.md).

| GPU | Architecture | VRAM | CPU | System RAM | GPU link (maximum) | Used for |
|---|---|---:|---|---:|---|---|
| RTX 3090 | Ampere `sm_86` | 24 GB (366 W limit) | Ryzen 9 3900X, 12 cores, AVX2 | 30.2 GiB usable | PCIe 4.0 x16 | NemoChonk Preview and Unbound, Hy4.1, Xing4.1 |
| RTX 4070 Laptop | Ada `sm_89` | 8 GB | Core i9-14900HX | 61.2 GiB usable | PCIe 4.0 x8 | Qwen4, Unbound six-bit dense, Glimmer (two identical laptops) |
| RTX 2060 Mobile | Turing `sm_75` | 6 GB (80 W) | Core i7-10750H, 6 cores, AVX2 | 30.6 GiB usable | PCIe 3.0 x8 | Qwen4 |

Every machine has an NVMe SSD. The RTX 3090 machine has two NVMe drives. Idle GPU links report
PCIe 1.0 because of power saving; under load they reach the maximum listed.

## What differs between the cards

- **Kernels are per architecture.** `sm_86`, `sm_89` and `sm_75` have different tensor-core
  instructions, shared-memory limits and cache sizes. A kernel tuned on one branch for one card is
  not assumed to help on another. For example the Turing branch replaces an `m16n8k32` INT8 MMA
  with four `m8n8k16` steps, and the Ada branches carry `sm_89`-specific MoE decode kernels.
- **The binding resource differs.** On the RTX 3090 with 32 GB of RAM, system RAM limits how many
  experts stay off disk. On the 8 GB laptops, VRAM and the x8 link limit how fast misses are served.
  On the RTX 2060, PCIe 3.0 x8 makes every expert copy expensive.
- **CPU features matter for hybrid execution.** CPU expert rows and Glimmer's CPU FFN rows use AVX2.
  The i9-14900HX has AVX-VNNI but not AVX-VNNI-INT8; the i7-10750H has neither. The i9 also has
  `waitpkg`, which one Ada branch uses to cool spin-waits.

## Operating system

All NBV measurements are on Linux with CUDA 13.x toolkits. NBV has not tested Windows.
Two open reports on the default branch concern Windows 11 on an RTX 3090 Ti:
[#2](https://github.com/schlambos/ninfer-beyond-vram/issues/2) (MSVC build failure from Linux-only
file I/O in NBV's Mistral 5 sidecar modules) and
[#3](https://github.com/schlambos/ninfer-beyond-vram/issues/3) (test failures and slower 512K and 1M
decode under WDDM than an older tip). Upstream's own Windows support does not imply that NBV's
additions work there.

## Settings used on the test machines

- `LimitMEMLOCK=infinity` for pinned host memory.
- NVIDIA persistence mode on (`nvidia-smi -pm 1`).
- The RTX 3090 runs used the `schedutil` governor under `acpi-cpufreq`; the [NemoChonk launch notes](models/nemochonk.md#recommended-3090--32-gb-launch-config)
  recommend `performance` for hybrid CPU+GPU runs.

[Back to the NBV overview](../../README.md)
