# InfiX-V1-preview

The `infix_v1` family runs through `ninfer-serve`. A single artifact carries the weights,
tokenizer, generation defaults and chat template. The model has 42 layers, including 41 MoE
layers that route each token to 13 of 288 experts.

## Convert from Hugging Face

Run these commands in the repository root on the inference machine. Use Bash, curl, Python
3.11 or newer with PyTorch and NumPy, and a filesystem supporting sparse files. **Use an empty
scratch directory.** The streaming driver deletes each shard after its last tensor is written.
Allow space for the approximately 121.3 GB artifact plus in-flight downloads and shards still
needed by later layers.

```bash
set -e
repo=InfiX-ai/InfiX-V1-preview
rev=f6914710a20bd8da433d60efad49eff5e97efff1
mkdir infix-source
curl -fsSL "https://huggingface.co/api/models/$repo/revision/$rev?blobs=true" \
  -o infix-source/hf.json
for file in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors.index.json; do
  curl -fsSL "https://huggingface.co/$repo/resolve/$rev/$file" -o "infix-source/$file"
done
python3 scripts/colab/infix_v1_hf_stream.py \
  --snapshot infix-source/hf.json --model infix-source --out InfiX-V1-preview.ninfer
```

The driver plans from safetensors headers and verifies complete shards against the revision's
SHA-256 digests before reading their tensors. The `infix_v1` recipe preserves BF16 matrices,
stores vectors in FP32 and repacks the original expert codes and scales as GGUF-MXFP4.
It skips the separate DFlash checkpoint. For a fully staged checkpoint that you want to keep,
use `python3 -m tools.convert --model HF_DIR --recipe infix_v1 --device cpu --out InfiX-V1-preview.ninfer`.

The streaming run verified and consumed all 124 shards. The artifact was 121,283,185,408 bytes:
296 BF16 tensors, 293 FP32 tensors, 82 GGUF-MXFP4 tensors and four frontend resources.
Its SHA-256 was `c51cfa07589ee086f0a6f42befa0ee91ee2d7550b6599537abfd4dab484bcce0`.

## Serve on a desktop RTX 3090 with 64 GB of RAM

Build the [standard server](../getting-started.md) and allow the process to lock host memory.
This configuration caps pinned experts at 48 GiB. The rest stay in the artifact on NVMe.

```bash
build/apps/ninfer-serve InfiX-V1-preview.ninfer \
  --model-id InfiX-V1-preview --host 127.0.0.1 --port 8080 \
  --max-context 4096 --max-concurrency 1 --kv-dtype bf16 \
  --expert-residency host --expert-host-mib 49152 --expert-locked-mib 0 \
  --embedding-residency host --host-cache-mib 1024 --spec none --no-cuda-graph
```

The 4,096-token window covers the prompt and response together. Checkpointed sequences use
linear BF16 KV storage even in sliding-window layers, which still attend to the last 512 tokens.
Host context images store complete prefixes. This prototype serves one text request at a time
without speculation, branched reads or CUDA graphs.

Use `/v1/chat/completions` or `/v1/messages`. The template defaults to direct answers;
set `chat_template_kwargs.enable_thinking` to `true` in Chat Completions to enable reasoning.
InfiX uses DSML tags for tool calls. Strict argument constraints and combined tools with
structured output are unsupported.

See [benchmarks](../benchmarks.md) for the measured workloads. The optional raw-logit
development runner requires configuring with `-DNINFER_INFIX_DEV_CLI=ON` and building the
`ninfer-infix` target.
