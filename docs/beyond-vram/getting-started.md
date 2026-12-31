# Getting started with NBV

NInfer - Beyond VRAM (NBV) publishes one branch per model and tested machine. Pick the branch first,
then build that branch. Building the default branch does not give you the Qwen4, Glimmer or
RTX 4070 Laptop Unbound work.

## 1. Choose the branch

| You want to run | On a card like | Branch | Guide |
|---|---|---|---|
| NemoChonk Preview or Unbound | RTX 3090 24 GB, 32 GB RAM | `nemochonk-3090` | [NemoChonk](models/nemochonk.md) |
| Unbound with six-bit dense weights and the Engram graft | RTX 4070 Laptop 8 GB, 61 GiB RAM | `aw2-stq-graft` | [NemoChonk](models/nemochonk.md#rtx-4070-laptop-unbound) |
| Qwen4-35B-A3B | RTX 2060 Mobile 6 GB | `exp/qwen4-g7-opt` | [Qwen4](models/qwen4.md) |
| Qwen4-35B-A3B | RTX 4070 Laptop 8 GB | `aw2-qwen4-max-throughput` | [Qwen4](models/qwen4.md#rtx-4070-laptop) |
| Muse Glimmer 1.5 30B | RTX 4070 Laptop 8 GB, 61 GiB RAM | `glimmer-aw1-ada-native` | [Glimmer](models/glimmer.md) |

Hy4.1, Xing4.1 and Agnes 3.1 have no ready public build; see [model support](model-support.md).

```bash
git clone --branch <branch> https://github.com/schlambos/ninfer-beyond-vram.git
cd ninfer-beyond-vram
```

## 2. Build

Every branch builds with the upstream CMake project. Follow
[Build NInfer-all on Linux](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/build-linux.md)
and set `CMAKE_CUDA_ARCHITECTURES` to your card: `86` for RTX 30, `89` for RTX 40, `75` for RTX 20.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DNINFER_BUILD_APPS=ON
cmake --build build --parallel
```

Branch notes:

- The RTX 2060 build used CUDA 13.4, GCC 15 and `-DNINFER_CUDA_PTX=OFF`; its exact command is in
  [`scripts/g7-qwen4/README.md`](https://github.com/schlambos/ninfer-beyond-vram/blob/exp/qwen4-g7-opt/scripts/g7-qwen4/README.md#build-and-conversion).
- The RTX 4070 Laptop Unbound build used GCC 13, CUDA 13.4 and `sm_89`; see
  [`scripts/aw2-nemochonk/README.md`](https://github.com/schlambos/ninfer-beyond-vram/blob/aw2-stq-graft/scripts/aw2-nemochonk/README.md#reproduce-on-a-fresh-aw2-installation).
- Builds that fetch media libraries need `scripts/fetch-media-sources.sh` first when no archive
  cache is available.

NBV tested Linux builds. Upstream documents Windows builds, but issue
[#2](https://github.com/schlambos/ninfer-beyond-vram/issues/2) reports that the default branch does
not compile with MSVC at `5735c34b5`.

## 3. Get the model

Each model guide names the artifact and how it was made. Some NBV artifacts are published downloads
(Unbound for NInfer). Others are local conversions or repacks of public checkpoints, documented with
the recipe and checksums on their branch; the weights themselves are not in Git.

## 4. Launch

Use the launch command in the model guide. Those commands are the tested configurations, not
minimum requirements. Keep `LimitMEMLOCK=infinity` (or `ulimit -l unlimited`) for pinned host memory.

All servers speak the upstream HTTP API. See
[Start the server](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/serving.md)
and [Startup flags](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/server-options.md).

## Coming from the old repository name

The repository was renamed from `ninfer-nemochonk-3090` to `ninfer-beyond-vram`. GitHub redirects
the old URL. Point existing clones at the new one:

```bash
git remote set-url origin https://github.com/schlambos/ninfer-beyond-vram.git
git fetch origin
```

[Back to the NBV overview](../../README.md)
