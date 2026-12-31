# NInfer - Beyond VRAM (NBV)

**Run models bigger than your GPU.**

NInfer - Beyond VRAM (NBV) is a specialized fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all)
for high-performance local LLM inference on consumer NVIDIA hardware. It adds native CUDA kernels,
offloading across GPU memory, system RAM and NVMe, speculative decoding and sensitivity-guided
quantization for one user on one machine.

> **Original RTX 3090 users:** the NemoChonk RTX 3090 build is still this branch. Go to
> [Original RTX 3090 setup](#original-rtx-3090-setup), or
> **[download Unbound for NInfer on Hugging Face](https://huggingface.co/schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer)**
> (57.8 GiB, NInfer v4, no conversion required).

## Fork credit

NBV is a fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all), which continues
[Neroued/ninfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line. The engine
architecture, model families, converter, server, most CUDA kernels and the guides under
[`docs/`](docs/README.md) come from upstream and its contributors ([CONTRIBUTORS.md](CONTRIBUTORS.md)).
NBV changes are stacked on top, with donor code from other projects credited in commits and in
[Lineage and credit](docs/beyond-vram/architecture.md#lineage-and-credit). The engine is Apache-2.0;
model weights keep their own licenses.

## How NBV started

NBV began as `ninfer-nemochonk-3090`: a 95B mixture-of-experts model (Mistral 5 Nano, about 7B active)
on one RTX 3090 with 24 GB of VRAM and 32 GB of system RAM. Neither memory could hold the routed
experts, so the work went into deciding which experts live in VRAM, which in pinned RAM and which are
read from NVMe, and into making each of those paths fast.

The same problem appears on smaller cards with smaller models, so NBV now covers dense and MoE models
from a 6 GB Turing laptop GPU through Ampere and Ada. The goal is useful single-user inference:
generation speed that holds up in real requests, measured against a reference so that quality loss
is visible. Loading an oversized model, or a peak tokens-per-second figure on its own, is not the goal.

## What NBV adds

- **Expert residency for MoE models.** Exclusive VRAM/RAM expert swapping (FXS), hot-expert locking,
  pinned host tiers, promotion of repeatedly missed experts, and KV memory lent to the expert cache.
  See [expert residency](docs/beyond-vram/engineering/expert-residency.md).
- **CPU and GPU working together.** Bit-exact AVX2 expert rows for misses, CPU-computed FFN rows for a
  dense model whose layers do not fit, and stream-level waits instead of polling kernels. See
  [hybrid inference](docs/beyond-vram/engineering/hybrid-inference.md).
- **Architecture-specific CUDA work** for `sm_86` (RTX 3090), `sm_89` (RTX 4070 Laptop) and `sm_75`
  (RTX 2060 Mobile). See [architecture](docs/beyond-vram/architecture.md).
- **Speculative decoding tuned per model and card**, including a fast proxy LM head for proposals and,
  on one branch, an opt-in lenient acceptance rule. See
  [speculative decoding](docs/beyond-vram/engineering/speculative-decoding.md).
- **Lossless weight transport** (scale codecs, entropy coding of FFN rows) kept separate from
  **lossy quantization** (mixed dense bits, STQ, GGUF mixes). See
  [weight compression](docs/beyond-vram/engineering/weight-compression.md) and
  [quantization](docs/beyond-vram/engineering/quantization.md).
- **Quality measurement** against a named reference: teacher-forced first-choice agreement,
  perplexity and small task sets. See [numerical fidelity](docs/beyond-vram/engineering/numerical-fidelity.md).

## Models, hardware and status

Each published implementation lives on its own branch. **No single checkout contains every
optimization.** The branches share upstream history but diverged for each model and card.

| Model | Branch | Implementation | Tested on | Status | Guide |
|---|---|---|---|---|---|
| Mistral 5 Nano 95B-A7B: NemoChonk Preview, Unbound | [`nemochonk-3090`](https://github.com/schlambos/ninfer-beyond-vram/tree/nemochonk-3090) (default) | `5735c34b5` (benchmarked build `23fd66cc0`) | RTX 3090 24 GB, 32 GB RAM | Published | [NemoChonk](docs/beyond-vram/models/nemochonk.md) |
| Mistral 5 Nano Unbound, six-bit dense, Engram graft | [`aw2-stq-graft`](https://github.com/schlambos/ninfer-beyond-vram/tree/aw2-stq-graft) | `f5d666600` engine, `4303090bf` deployment record | RTX 4070 Laptop 8 GB, 61 GiB RAM | Published | [NemoChonk](docs/beyond-vram/models/nemochonk.md#rtx-4070-laptop-unbound) |
| Qwen4-35B-A3B | [`exp/qwen4-g7-opt`](https://github.com/schlambos/ninfer-beyond-vram/tree/exp/qwen4-g7-opt) | `22bca9292` | RTX 2060 Mobile 6 GB, 31 GiB RAM | Published, experimental | [Qwen4](docs/beyond-vram/models/qwen4.md) |
| Qwen4-35B-A3B | [`aw2-qwen4-max-throughput`](https://github.com/schlambos/ninfer-beyond-vram/tree/aw2-qwen4-max-throughput) | `8a4361b40` | RTX 4070 Laptop 8 GB, 61 GiB RAM | Published | [Qwen4](docs/beyond-vram/models/qwen4.md#rtx-4070-laptop) |
| Muse Glimmer 1.5 30B (dense) | [`glimmer-aw1-ada-native`](https://github.com/schlambos/ninfer-beyond-vram/tree/glimmer-aw1-ada-native) | `bc4d52dd5` | RTX 4070 Laptop 8 GB, 61 GiB RAM | Published | [Glimmer](docs/beyond-vram/models/glimmer.md) |
| Hy4.1 Flash | [`exp/hy41-opt`](https://github.com/schlambos/ninfer-beyond-vram/tree/exp/hy41-opt) | `23fd66cc0` (earlier work) | RTX 3090 24 GB | Earlier work published; later Candidate D source not public | [Hy4.1](docs/beyond-vram/models/hy41.md) |
| Xing4.1 Flash | none | not public | RTX 3090 24 GB | Local experiment | [Xing4.1](docs/beyond-vram/models/xing41.md) |
| Agnes 3.1 Flash and Pro | none | none | none | In development | [Agnes 3.1](docs/beyond-vram/models/agnes31.md) |

The `fleet-combined` and `exp/fleet-combined-build-test-20261229` branches are integration
snapshots (`0b8bf0967` and `854fc8542`). Neither is a current unified release. Details:
[model support](docs/beyond-vram/model-support.md) and [hardware](docs/beyond-vram/hardware.md).

## Pick a build

1. Find your model in the table above and use that branch.
2. If your card differs from the tested one, check [hardware](docs/beyond-vram/hardware.md). Kernels
   tuned for one architecture are not automatically the best, or even selected, on another.
3. For a model NBV has not worked on, start from [upstream NInfer-all](https://github.com/iamwavecut/ninfer-all),
   which supports more models, GPUs and platforms than NBV has tested.

[Getting started](docs/beyond-vram/getting-started.md) has the build and run steps for each branch.

## Measured highlights

Single-user measurements on the tested machines. Each figure belongs to its own model, workload and
statistic, so the rows are not a ranking. Methods and limits are in
[benchmarks](docs/beyond-vram/benchmarks.md).

| Model | GPU | Build | Result | Workload and statistic | Limitation |
|---|---|---|---|---|---|
| NemoChonk Preview | RTX 3090 | `23fd66cc0` | **111.56 tok/s** | 5 prompts × 2 rounds × 400 tokens, greedy; mean of category medians | 42 file-backed expert misses with zero recorded miss-read bytes; not proof of zero physical reads |
| Unbound, six-bit dense + graft | RTX 4070 Laptop | `f5d666600` source | **49.28 tok/s** | Same 2 × 400 benchmark, drafting off | Five-bit dense was faster (52.39) with lower agreement |
| Qwen4-35B-A3B, UD3.5 IQ2_S with Q6_K heads | RTX 2060 Mobile | `22bca9292` | **74.21 tok/s** | Short prose: 51-token prompt, 1,024 tokens, greedy, MTP + n-gram drafts; one request | Stock Q5_K head on the same binary measured 75.67 |
| Qwen4-35B-A3B, GSQ-RCO IQ3_XXS Uncensored | RTX 4070 Laptop | `4082e8332` (local) | **156.3 tok/s** | Short code request of the UD3.5 evaluation, 384 tokens, greedy, MTP + n-gram drafts | Build not on GitHub. The public branch's 202.755 median is an older 32-case measurement |
| Muse Glimmer 1.5 30B | RTX 4070 Laptop | `bc4d52dd5` | **26.77 tok/s** | Sustained 1,024-token request, model-generated tokens only; 27.44 under the replay script's convention | Uses opt-in lenient draft acceptance, which changes outputs |
| Hy4.1 Flash Candidate D | RTX 3090 | `1b4b29d1b` (local) | **31.265 tok/s** | Mean server decode over six workloads | Experimental; perplexity 2.23% worse than Q4, slower prefill, source not public |

## How the engine uses memory

NBV treats VRAM, pinned RAM and NVMe as tiers for one model. Hot weights and the KV cache stay on the
GPU. Colder routed experts (MoE) or FFN rows (dense Glimmer) sit in pinned RAM, where the CPU can
compute with them or copy them to the GPU over PCIe. The rest is read from the artifact on NVMe.
The hard part is the policy: what to keep where, when to move it, and which side computes. Read
[architecture](docs/beyond-vram/architecture.md) for the overview and
[hybrid inference](docs/beyond-vram/engineering/hybrid-inference.md) for the CPU/GPU split.

## Documentation

- [Getting started](docs/beyond-vram/getting-started.md) · [Hardware](docs/beyond-vram/hardware.md) ·
  [Model support](docs/beyond-vram/model-support.md) · [Benchmarks](docs/beyond-vram/benchmarks.md) ·
  [Architecture](docs/beyond-vram/architecture.md)
- Models: [NemoChonk](docs/beyond-vram/models/nemochonk.md) · [Qwen4](docs/beyond-vram/models/qwen4.md) ·
  [Glimmer](docs/beyond-vram/models/glimmer.md) · [Hy4.1](docs/beyond-vram/models/hy41.md) ·
  [Xing4.1](docs/beyond-vram/models/xing41.md) · [Agnes 3.1](docs/beyond-vram/models/agnes31.md)
- Engineering: [expert residency](docs/beyond-vram/engineering/expert-residency.md) ·
  [hybrid inference](docs/beyond-vram/engineering/hybrid-inference.md) ·
  [speculative decoding](docs/beyond-vram/engineering/speculative-decoding.md) ·
  [quantization](docs/beyond-vram/engineering/quantization.md) ·
  [weight compression](docs/beyond-vram/engineering/weight-compression.md) ·
  [numerical fidelity](docs/beyond-vram/engineering/numerical-fidelity.md)
- Upstream guides: [documentation map](docs/README.md), [Mistral 5](docs/mistral5.md),
  [Linux build](docs/build-linux.md), [server options](docs/server-options.md)

## Original RTX 3090 setup

This is the setup the fork was built for: NemoChonk Nano 95B-A7B on one RTX 3090 (24 GB, `sm_86`),
32 GB of system RAM (about 30 GiB usable on Linux) and an NVMe SSD. It was tested on Linux. The full
engineering history, benchmark table and rejected approaches are in
[NemoChonk](docs/beyond-vram/models/nemochonk.md).

### Build for RTX 3090 (`sm_86`) on Linux

Follow [`docs/build-linux.md`](docs/build-linux.md) with `-DCMAKE_CUDA_ARCHITECTURES=86`:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-sm86 --parallel
```

If CMake links CUDA 12 host libraries next to CUDA 13 headers, struct layouts disagree and route
profiles break. See [the CUDA ABI note](docs/beyond-vram/models/nemochonk.md#cuda-1213-abi-trap).

A native Windows (MSVC) build of this branch fails at `5735c34b5`
([issue #2](https://github.com/schlambos/ninfer-beyond-vram/issues/2)), and a Windows 11 WDDM report
shows test failures and slower long-context decode than an older tip
([issue #3](https://github.com/schlambos/ninfer-beyond-vram/issues/3)). Both are open.

### Download Unbound for NInfer

The [ready-to-run NInfer v4 release](https://huggingface.co/schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer)
contains the `.ninfer` file tested on the reference RTX 3090. You don't need the original checkpoint
or a conversion step.

On a 32 GB system, **stop any running model servers before downloading**. From the repository root,
use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download the
model and verify its SHA-256:

```bash
hf download schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer \
  Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer \
  SHA256SUMS.txt LICENSE.md NOTICE \
  --local-dir ./models/unbound
(cd ./models/unbound && sha256sum -c SHA256SUMS.txt)
```

Check for `OK` before launching. To reproduce the conversion yourself, use
[Mistral-5-Nano-95B-A7B-Unbound by nokeep](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound)
with the [`mistral5_mxfp4` recipe](docs/weight-conversion.md).

### Recommended 3090 + 32 GB launch config

Unbound loaded with a 262,144-token context limit and returned a text completion on the reference
system. That checks startup and generation, not full-context recall or throughput; the throughput
figures above were measured with Preview. To serve Preview or Uncensored v2 instead, change both the
file path and `--model-id`.

Set `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) so pinned host allocations succeed. For hybrid
CPU+GPU execution, use the `performance` CPU governor and `sudo nvidia-smi -pm 1`.

```bash
export NINFER_NO_FUSED_NARROW=1   # required: fused narrow path stays off
./build-sm86/apps/ninfer-serve \
  ./models/unbound/Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer \
  --model-id Mistral-5-Nano-95B-A7B-Unbound \
  --max-concurrency 1 \
  --host 0.0.0.0 --port 8080 \
  --expert-residency host \
  --expert-host-mib 26500 \
  --host-cache-mib 512 \
  --expert-fxs \
  --expert-pal1 \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-cache-adaptive \
  --structured-output \
  --max-context 262144
```

`--expert-fxs` and `--expert-lock` are mutually exclusive. With 64 GB or more of RAM you can pin the
whole expert table; see [NemoChonk](docs/beyond-vram/models/nemochonk.md#portability-and-the-32-gb-target).

## Repository branches

The model branches are in the [table above](#models-hardware-and-status). `master` is an untouched
mirror of upstream. The historical NemoChonk optimization branches (`opt/*`, `sync/*`, `fix/*`,
`pr1-*`, `pr2-*`, `exp/fxs-wide-prefill-pal1-3090`) are kept as they were and listed in
[NemoChonk branches](docs/beyond-vram/models/nemochonk.md#repository-branches).

To update an existing clone after the rename to `ninfer-beyond-vram`:

```bash
git remote set-url origin https://github.com/schlambos/ninfer-beyond-vram.git
```

## Upstream & License

All core engine architecture, prefill spans, MXFP4/GDN/DSA kernels, and upstream docs (`docs/`) come
from [**iamwavecut/ninfer-all**](https://github.com/iamwavecut/ninfer-all), continuing
[NInfer](https://github.com/Neroued/ninfer) through the `NInfer-3090` line.

The engine is licensed under **Apache-2.0**, matching upstream ([LICENSE](LICENSE)). Vendored
libraries keep their notices under [`third_party/`](third_party). Model weights have their own
licenses. For Unbound, see the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound/blob/main/LICENSE.md)
and [nokeep attribution notice](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound/blob/main/NOTICE).
