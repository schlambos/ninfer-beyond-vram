# NInfer - Beyond VRAM (NBV)

**Run models bigger than your GPU — one branch, one build, one server.**

NInfer - Beyond VRAM (NBV) is a native C++/CUDA inference engine for consumer NVIDIA GPUs from 6 GB to 24 GB of VRAM. It runs large mixture-of-experts and dense models by tiering weights across VRAM, pinned system RAM and NVMe, with native low-bit kernels, exact speculative decoding and long-context serving up to 1M tokens.

NBV is a specialized fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0). All development is on **`nbv-trunk`**, the repository default and only active branch. One checkout builds every supported family; one `ninfer-serve` binary serves them all.

[Quick start](#quick-start) · [Architecture & capabilities](#architecture--capabilities) · [Tested hardware](#tested-hardware-configurations) · [Models & performance](#models-and-verified-performance) · [Documentation](#documentation) · [License & credit](#license--credit)

## Architecture & capabilities

- **Native C++/CUDA engine** for consumer NVIDIA GPUs from 6 GB to 24 GB VRAM, with architecture-specific paths for Turing (`sm_75`), Ampere (`sm_86`) and Ada (`sm_89`).
- **Tiered residency across VRAM, pinned RAM and NVMe.** Hot weights and KV stay on the GPU; colder experts and FFN rows live in pinned host RAM; the remainder streams from NVMe. Expert cache, host tiers and KV memory are sized to the machine.
- **Native low-bit kernels** for EXL3, OrbitQuant STQ, MXFP4 and GGUF/IQ formats (including IQ4_XS), with exact verification where lossless behavior is required.
- **Exact speculative decoding** with DFlash2, DSpark, MTP and n-gram context lookup.
- **Long-context serving** up to 1M tokens (1,048,576) on the proven Agnes 3.1 configurations, 262K on 8 GB / 6 GB laptops and 131K for Inkling 2 Mini.
- **OpenAI, Anthropic and llama.cpp compatible HTTP APIs** from one `ninfer-serve` process: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/completions`, `/completion`, `/tokenize` and more.

## Tested Hardware Configurations

Every row below is a complete, tested machine configuration, not a minimum requirement. Idle PCIe links downshift to Gen1 for power saving; the table lists the maximum link each machine negotiates under load.

| Configuration | GPU & compute capability | VRAM | PCIe (max) | CPU (cores/threads, SIMD) | System RAM | Storage / key constraint |
|---|---|---|---|---|---|---|
| **Desktop — RTX 3090 24 GB** | NVIDIA RTX 3090, `sm_86` | 24 GB (24,576 MiB, 366 W limit) | Gen4 x16 | AMD Ryzen 9 3900X, 12C/24T, AVX2 | 64 GB DDR4-3000 (60.68 GiB usable) | Dual NVMe (SN850 + DRAM-less BG6; 11.12 GB/s measured concurrent ceiling). 60.7 GiB RAM sets the host-tier size. |
| **Desktop — RTX 3070 8 GB** *(contributor-tested)* | NVIDIA RTX 3070, `sm_86` | 8 GB | Gen4 x16 | AMD Ryzen 7 7800X3D, 8C/16T, Zen 4 AVX-512 | DDR5, ≥64 GB (exact capacity/speed unverified; 47.8 GiB peak host RSS observed on NemoChonk) | 8 GB VRAM; host RAM + NVMe expert residency. Source storage configuration not recorded. |
| **Laptop — RTX 4070 Mobile 8 GB** | NVIDIA RTX 4070 Laptop, `sm_89` | 8 GB (8,188 MiB) | Gen4 x8 | Intel Core i9-14900HX, 8P+16E (24C/32T), AVX2 + AVX-VNNI + WAITPKG | 64 GB DDR5 (~61.2 GiB usable) | 8 GB VRAM and half-width PCIe Gen4 x8; NVMe-backed artifact. |
| **Laptop — RTX 2060 Mobile 6 GB** | NVIDIA RTX 2060 Mobile, `sm_75` | 6 GB (6,144 MiB, 80 W TGP) | Gen3 x8 wired (x16-capable slot) | Intel Core i7-10750H, 6C/12T, AVX2 | 32 GB DDR4 (~30.6 GiB usable) | 6 GB VRAM and PCIe Gen3 x8; NVMe-backed artifact. |

The Desktop RTX 3070 row is contributor-tested; the other three are NBV's fleet-tested configurations.

## Models and verified performance

All figures below are single-user measurements on the stated hardware, quantization, context and workload, drawn from verified project evidence. They are not a cross-model ranking. Workloads, exactness notes and caveats are in [Benchmarks](docs/beyond-vram/benchmarks.md).

### Proven fleet configurations

| Model (family) | Quantization & decoding | Context | Hardware | Verified decode / prefill |
|---|---|---|---|---|
| **Agnes 3.1 Pro** (`qwen4_exp`) | EXL3 z256 + DFlash2 + n-gram lookup | 1,048,576 (1M) | Desktop RTX 3090 24 GB + 64 GB DDR4 | **Decode:** 60.44 tok/s aggregate over six greedy prompts (short 50.53, arithmetic 60.08, reasoning 68.27, prose 59.65, tool 57.46, 12K 63.72); 33.67 tok/s at 244K deep retrieval. **Prefill:** 1,801 tok/s at 12K; 1,057.9 tok/s at 244K deep retrieval. |
| **Agnes 3.1 Flash** (`qwen4_exp`) | Mixed STQ + MTP + n-gram lookup | 1,048,576 (1M) | Laptop RTX 4070 Mobile 8 GB + 64 GB DDR5 | **Decode:** 80.2 tok/s average on a 60-task AutomationBench; trunk warm-probe medians 65.66–85.10 tok/s (short reason 65.66, short code 85.10, 2K filler 84.14, 12K filler 75.65, JSON/toolish 77.78); long-context 70.94 / 61.95 / 61.72 tok/s at 32K / 100K / 250K. **Prefill:** 453.9 tok/s average on the 60-task bench; 2,658 tok/s first pass at 12K. |
| **Agnes 3.1 Flash** (`qwen4_exp`) | Mixed STQ + MTP + n-gram lookup | 262,144 (262K) | Laptop RTX 2060 Mobile 6 GB + 32 GB DDR4 | **Decode:** 35.15 tok/s mean on the matched workload set; 32.6 tok/s server decode at 54.5K context; counting suite 63.95 tok/s wall / 96.2 tok/s server. **Prefill:** 647.2 / 640.5 / 603.5 tok/s at 10K / 54K / 121K. |
| **Mistral 5 Nano 95B-A7B / NemoChonk Unbound** (`mistral5`) | STQ6 dense + MXFP4 routed + MTP + n-gram lookup | 262,144 (262K) | Laptop RTX 4070 Mobile 8 GB + 64 GB DDR5 | **Decode:** 71.66 tok/s aggregate over six greedy requests (smoke 78.31, parallel tools 76.69, code 68.30, prose 66.10, edit 79.13, 10K needle 70.93; 6/6 exact vs prior build). **Prefill:** 562.12 tok/s on the 10K needle; short prompts 122.8–244.6 tok/s. |
| **Inkling 2 Mini** (`inkling2`) | UD-IQ4_XS + DSpark/DFlash2 drafter + n-gram lookup | 131,072 (131K) | Laptop RTX 2060 Mobile 6 GB + 32 GB DDR4 | **Decode:** 28.56–42.91 tok/s across seven greedy workloads (arithmetic 34.66, chat 32.67, tool 28.56, needle 1.4K 35.36, 4.7K 42.91, 32K 36.08, 65K 29.33). **Prefill:** 42.67–468.69 tok/s (short arithmetic 70.75, chat 65.67, tool 42.67; needles 282.99 / 376.11 / 468.69 / 374.74). |
| **InfiX-V1-preview** (`infix_v1`) | BF16 / FP32 + GGUF-MXFP4, plain decoding; optional DFlash2 sidecar | 33,792 | Desktop RTX 3090 24 GB + 64 GB DDR4 | **Aggregate (six OpenAI calls):** 44.41 tok/s prefill, 4.53 tok/s decode. **32K retrieval:** 48.10 tok/s prefill, exact passcode. [Configuration and limits](docs/beyond-vram/models/infix-v1.md). |

### Contributor-tested: Desktop RTX 3070 8 GB

**Contributor-tested** on a desktop RTX 3070 8 GB (`sm_86`), AMD Ryzen 7 7800X3D (Zen 4 AVX-512), PCIe 4.0 x16, DDR5 (≥64 GB; exact capacity/speed unverified). These are contributor results on that rig, not fleet measurements.

| Model & configuration | Decode (tok/s) | Prefill (tok/s) | Memory / quality notes |
|---|---|---|---|
| **Agnes 3.1 Flash** (`stq4`, MTP; 100% lossless bit-exact vs plain) | 82.8 @4K, 76.7 @32K, 73.7 @128K, 74.4 @256K; code edit 134.8–145.8; prose 71.7–76.5 | 3,186 / 3,081 / 2,850 / 2,642 @4K / 32K / 128K / 256K | ~4.3 GiB VRAM expert cache; 20/24 behavior gate (0 hallucinations). |
| **Mistral 5 Nano 95B-A7B / NemoChonk Unbound** (`dense6`, 128K with zero-VRAM shortlist MTP-2; 100% lossless bit-exact vs plain) | 78.2 @4K, 82.3 @32K, 71.4 @128K; code edit 81.6 (90.0 with `ngram8`); prose 76.8 | 580 / 608 / 605 @4K / 32K / 128K (`--prefill-chunk 1024`) | 7,723 MiB peak VRAM / 47.8 GiB host RSS; 23/24 behavior gate (24/24 capable, 0 hallucinations). |
| **Mistral 5 Nano 95B-A7B / NemoChonk Unbound** (256K plain, no MTP) | 72.3 / 71.2 / 63.8 / 62.4 @4K / 32K / 128K / 256K | 582–613 | 7,742 MiB peak VRAM / 46.9 GiB host RSS. |
| **Qwen4-35B-A3B** (MTP) | 121.6 / 122.9 / 115.0 / 120.7 @4K / 32K / 128K / 256K; code edit 252.9–273.5 | 4,500 / 4,482 / 4,093 / 3,758 @4K / 32K / 128K / 256K | 7,713 MiB peak VRAM / 18.8 GiB host RSS; 23/24 behavior gate (0 hallucinations). |
| **Looped-Qwen4** (`T=3`, 72L, MTP) | 76.5 / 76.9 / 74.7 @4K / 32K / 128K; code edit 148.7–156.7 | 2,433 / 2,396 / 2,180 @4K / 32K / 128K | — |

### Other compiled model families in `nbv-trunk`

These families compile in `nbv-trunk`; none has a live-verified trunk speed claim here.

| Family | Status in `nbv-trunk` |
|---|---|
| `gemma4` | Compiled in trunk; no live-verified trunk speed claim. |
| `hy4_flash` | Compiled in trunk; no live-verified trunk speed claim. |
| `xing4_1_flash` | Compiled in trunk; no live-verified trunk speed claim. |
| `raon1` | Compiled in trunk; not load-tested on a Raon-1 artifact; no live-verified trunk speed claim. |
| `muse_glimmer` | Compiled in trunk; no live-verified trunk speed claim. |

## Quick Start

### Prerequisites

- Linux with a CUDA-capable NVIDIA GPU and driver.
- CUDA Toolkit: 12.8 or newer for `75`/`86`/`89` builds (verified fleet builds used CUDA 13.3 and 13.4).
- CMake 3.28 or newer, Ninja, GCC/G++, `pkg-config`, `meson`, `nasm`, `zlib` and `zstd` development packages. Run `scripts/fetch-media-sources.sh` once if the pinned media libraries are not already cached.
- For pinning host memory: `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in a service unit).

### Clone and build

```bash
git clone --branch nbv-trunk https://github.com/schlambos/ninfer-beyond-vram.git
cd ninfer-beyond-vram

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_CUDA_PTX=OFF \
  -DNINFER_STATIC_CUDA_LIBS=OFF \
  -DBUILD_TESTING=OFF \
  -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build build --target ninfer-serve --parallel
```

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU family: `75` Turing (RTX 20 series), `86` Ampere (RTX 30 series), `89` Ada (RTX 40 series), or a semicolon-separated multi-arch list such as `"75;86;89"`. The default is `86`. On a machine with multiple CUDA toolkits, also pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCUDAToolkit_ROOT=/path/to/cuda`.

### Obtain or convert weights from Hugging Face

For [InfiX-V1-preview](docs/beyond-vram/models/infix-v1.md), the streaming converter downloads and verifies each shard, repacks the original MXFP4 experts and removes consumed shards as it writes the artifact. The standard `ninfer-serve` target includes `infix_v1`.

Published `.ninfer` artifacts can be downloaded directly. For example: Qwen4-35B-A3B and Inkling 2 Mini:

```bash
pip install -U "huggingface_hub[cli]"

hf download WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all \
  Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer --local-dir models
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all \
  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --local-dir models

hf download WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all \
  Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --local-dir models
```

To convert from a Hugging Face checkpoint or GGUF instead, use `python3 -m tools.convert`. Example — Qwen4-35B-A3B from Unsloth's GGUF (`docs/qwen4-conversion.md` has the full details):

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B \
  --include '*.json' --include 'tokenizer-compat/*'
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/Qwen4-35B-A3B-GGUF \
  --include 'UD-Q4_K_M/*' --include mmproj-BF16.gguf
python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --source ngram=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --source vision=models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b --proposal \
  --out models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer
```

Mistral 5 Nano, Inkling 2 Mini, Muse Glimmer and the other families have conversion recipes in [Conversion recipes](docs/model-conversion.md), [Mistral 5](docs/mistral5.md) and [Inkling 2](docs/inkling2.md). Weight files are not stored in Git.

### Serve and test

Example — Qwen4-35B-A3B with host-resident experts (adjust residency, context and draft flags to your GPU/RAM):

```bash
./build/apps/ninfer-serve models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --model-id qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 1 \
  --expert-residency host --embedding-residency host \
  --kv-dtype int8 --spec mtp --draft-tokens 7 \
  --lookup-ngram 8 --lookup-draft-tokens 7
```

Example — Inkling 2 Mini using a repo launch config on a smaller GPU:

```bash
./build/apps/ninfer-serve models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer \
  --config configs/inkling2-mini-host.ini \
  --max-context 32768 --max-concurrency 1 \
  --spec dspark --draft-tokens 3 --draft-min-p 0.5 --lookup-ngram 8
```

The server is ready when `/health` returns OK; test both health and a chat completion:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
```

Tested launch patterns for the fleet configurations are in the model guides under [docs/beyond-vram](docs/beyond-vram/README.md). For the full HTTP API — including Anthropic `/v1/messages`, OpenAI `/v1/responses` and llama.cpp endpoints — see [HTTP serving](docs/serving.md) and [Server endpoints](docs/server-endpoints.md).

## Documentation

- **NBV guides:** [Documentation index](docs/beyond-vram/README.md) · [Getting started](docs/beyond-vram/getting-started.md) · [Architecture](docs/beyond-vram/architecture.md) · [Tested hardware](docs/beyond-vram/hardware.md) · [Model support](docs/beyond-vram/model-support.md) · [Benchmarks](docs/beyond-vram/benchmarks.md)
- **Model guides:** [Agnes 3.1](docs/beyond-vram/models/agnes31.md) · [Mistral 5 Nano / NemoChonk](docs/beyond-vram/models/nemochonk.md) · [Inkling 2 Mini](docs/beyond-vram/models/inkling2.md) · [Qwen4-35B-A3B](docs/beyond-vram/models/qwen4.md) · [Muse Glimmer 1.5](docs/beyond-vram/models/glimmer.md) · [Hy4.1 Flash](docs/beyond-vram/models/hy41.md) · [Xing4.1 Flash](docs/beyond-vram/models/xing41.md)
- **Engineering:** [Expert residency](docs/beyond-vram/engineering/expert-residency.md) · [Hybrid CPU/GPU inference](docs/beyond-vram/engineering/hybrid-inference.md) · [Speculative decoding](docs/beyond-vram/engineering/speculative-decoding.md) · [Quantization](docs/beyond-vram/engineering/quantization.md) · [Weight compression](docs/beyond-vram/engineering/weight-compression.md) · [Numerical fidelity](docs/beyond-vram/engineering/numerical-fidelity.md)
- **Inherited engine & API reference:** [Documentation map](docs/README.md) · [HTTP serving](docs/serving.md) · [Server options](docs/server-options.md) · [CLI options](docs/options.md) · [Chat Completions](docs/chat-completions.md) · [Responses](docs/responses.md) · [Messages](docs/messages.md) · [Structured output](docs/structured-output.md)

The repository's earlier per-model development branches are preserved as `archive/<branch>` tags for history. They are not needed to build or run NBV.

## License & credit

NBV is built on [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0), which continues [Neroued/ninfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line and carries the work of several forks. Full contributor credits are in [CONTRIBUTORS.md](CONTRIBUTORS.md). NBV keeps the upstream [LICENSE](LICENSE) and all third-party license and copyright notices intact, including notices under [`third_party/`](third_party) and in individual source files.

Model weights are not part of this repository and remain under their publishers' licenses — for example, the Mistral 5 Ecosystem Open-Weight License for Mistral 5 Nano and NemoChonk, and Apache-2.0 for Qwen4 and related releases. See each model's Hugging Face card before use.
