# Getting started with NBV

NInfer - Beyond VRAM (NBV) uses **one branch, one build and one server binary**: `nbv-trunk`
contains the engine, the supported model families and the converters, and `ninfer-serve` serves all
supported families. Earlier per-model branches are kept only as `archive/<branch>` tags; they are
not needed to build or run NBV.

## 1. Clone `nbv-trunk`

```bash
git clone --branch nbv-trunk https://github.com/schlambos/ninfer-beyond-vram.git
cd ninfer-beyond-vram
```

## 2. Prerequisites and build

Requirements: Linux, an NVIDIA GPU and driver, a CUDA Toolkit compatible with your GPU (12.8 or
newer for `75`/`86`/`89`; verified fleet builds used CUDA 13.3 and 13.4), CMake 3.28 or newer,
Ninja, GCC/G++, `pkg-config`, `meson`, `nasm`, and the `zlib` and `zstd` development packages.
Run `scripts/fetch-media-sources.sh` once when the pinned media source archives are not cached.

Build the Release products with the verified flags:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_CUDA_PTX=OFF \
  -DNINFER_STATIC_CUDA_LIBS=OFF \
  -DBUILD_TESTING=OFF \
  -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build build --target ninfer-serve --parallel
```

Choose `CMAKE_CUDA_ARCHITECTURES` for your GPU:

| Value | Target |
|---|---|
| `75` | Turing (RTX 20 series) |
| `86` (default) | Ampere (RTX 30 series); also runs on Ada |
| `89` | Ada (RTX 40 series) |
| `"75;86;89"` | Multi-architecture binary |

Add `--target ninfer-infix` to build the standalone InfiX-V1 CLI target too. If more than one CUDA
toolkit is installed, point CMake at the intended one with
`-DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCUDAToolkit_ROOT=/path/to/cuda`.

## 3. Get weights from Hugging Face

Weight files are not stored in Git. Published `.ninfer` artifacts can be downloaded directly with
the Hugging Face CLI (`pip install -U "huggingface_hub[cli]"`), for example:

```bash
hf download WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all \
  Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer --local-dir models
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all \
  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --local-dir models

hf download WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all \
  Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --local-dir models
```

To convert from a checkpoint or GGUF instead, use the Python converter from the repository root.
Qwen4-35B-A3B from Unsloth's GGUF:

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

Mistral 5 Nano:

```bash
python3.11 -m tools.convert --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --recipe mistral5_mxfp4 --device cpu --rows-per-chunk 4096 --artifact-version 4 \
  --name 'NemoChonk Nano 95B A7B Preview MXFP4' \
  --out NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
```

See [Conversion recipes](../model-conversion.md), [Qwen4 conversion](../qwen4-conversion.md),
[Mistral 5](../mistral5.md) and [Inkling 2](../inkling2.md) for all recipes and companion files.

## 4. Launch

Keep pinned host memory available with `LimitMEMLOCK=infinity` in systemd or
`ulimit -l unlimited` in a shell. Example for Qwen4-35B-A3B with host-resident experts:

```bash
./build/apps/ninfer-serve models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --model-id qwen4-35b-a3b --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 1 \
  --expert-residency host --embedding-residency host \
  --kv-dtype int8 --spec mtp --draft-tokens 7 \
  --lookup-ngram 8 --lookup-draft-tokens 7
```

Example for Inkling 2 Mini using a repository launch config:

```bash
./build/apps/ninfer-serve models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer \
  --config configs/inkling2-mini-host.ini \
  --max-context 32768 --max-concurrency 1 \
  --spec dspark --draft-tokens 3 --draft-min-p 0.5 --lookup-ngram 8
```

Check readiness and send a chat request:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

The tested launch patterns for each proven model are in the model guides. For the full HTTP API
and start-up flags see [HTTP serving](../serving.md), [Server endpoints](../server-endpoints.md) and
[Server options](../server-options.md).

## Coming from the old repository name

The repository was renamed from `ninfer-nemochonk-3090` to `ninfer-beyond-vram`; GitHub redirects
the old URL. Point existing clones at the new one:

```bash
git remote set-url origin https://github.com/schlambos/ninfer-beyond-vram.git
git fetch origin
```

[Back to the NBV overview](../../README.md)
