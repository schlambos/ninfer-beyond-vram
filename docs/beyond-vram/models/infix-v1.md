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

## Optional DFlash2 sidecar

The published DFlash2 drafter is a separate checkpoint, so it is attached at load and never
copied into the target artifact. Download both files of the same revision directly on the
inference machine and keep them beside each other:

```bash
repo=InfiX-ai/InfiX-V1-preview
rev=f6914710a20bd8da433d60efad49eff5e97efff1
mkdir -p infix-dflash
for file in dflash/config.json dflash/model.safetensors; do
  curl -fsSL "https://huggingface.co/$repo/resolve/$rev/$file" -o "infix-dflash/$(basename $file)"
done
sha256sum infix-dflash/config.json infix-dflash/model.safetensors
# c6dcaedb08ecaea4bf0a71bd95c213ca940eac0aa31498e9c983b2e7dcfb3e19  config.json
# 6fb408f35ce31e83e11925de34bf74186bff3a466b818d4d0ece3f8c53eedd6a  model.safetensors
```

The engine converts the BF16 safetensors into its own operands at load. It refuses any other
geometry than the published one: 5 layers, hidden 4,096, 64 query and 8 key/value heads of 128,
a 1,024-token sliding window with learned attention sinks, block 8, taps `[1, 10, 20, 30, 39]`,
a rank-512 selector over 16 candidates and mask token 128799. Attach it with
`--spec dflash2 --draft-model infix-dflash/model.safetensors --draft-tokens 7 --ngram-draft-tokens 0`;
context-lookup drafting (`--lookup-ngram 4 --lookup-draft-tokens 7`) and the adaptive
verification width (`--adaptive-mtp`) work beside it. `--ngram-draft-tokens 0` is required:
the engine's default copy-draft width is not implemented for this family.

Speculation is exact here — every proposal is verified by the target — but on the reference
desktop it measured slower than plain decoding, because a verification round reads several times
the experts of a single-token step and expert delivery, not compute, sets the pace. The
recommended configuration below therefore decodes plainly. The measurements are in
[Benchmarks](../benchmarks.md#infix-v1-preview--rtx-3090-24-gb--64-gb-ddr4).

## Serve on a desktop RTX 3090 with 64 GB of RAM

Build the [standard server](../getting-started.md) and allow the process to lock host memory.
This configuration keeps the routed experts off the GPU and gives the host tier 49 GiB of
pinned RAM, which follows the conversation instead of holding a fixed set of experts.

```bash
export NINFER_HOST_TIER_MIB=50176
export NINFER_HOST_EXCLUSIVE=1
build/apps/ninfer-serve InfiX-V1-preview.ninfer \
  --model-id InfiX-V1-preview --host 127.0.0.1 --port 8080 \
  --max-context 33792 --max-concurrency 1 --kv-dtype bf16 --prefill-chunk 2048 \
  --expert-residency disk --embedding-residency host --host-cache-mib 1536 \
  --expert-profile infix-placement.json \
  --spec none --no-cuda-graph
```

`--expert-profile` seeds the host tier and the device cache from recorded route counts. Record
one with `--expert-profile-out FILE` over a few ordinary requests; keep the evaluation prompts
out of it. Without the option the tiers start empty and learn from the first requests.

The 33,792-token window covers the prompt and response together. It costs about 1.5 GiB of
BF16 KV: 31 of the 42 layers keep a bounded ring for their 512-token sliding window, and the 11
full-attention layers keep linear BF16 planes. Host context images store complete prefixes.
This configuration serves one text request at a time, without branched reads.

Use `/v1/chat/completions` or `/v1/messages`. The template defaults to direct answers;
set `chat_template_kwargs.enable_thinking` to `true` in Chat Completions to enable reasoning.
InfiX uses DSML tags for tool calls. Strict argument constraints and combined tools with
structured output are unsupported.

## What the engine does for this family

- **Compact expert banks.** Wide (prefill) calls sweep 32-slot banks instead of a whole-layer
  bank, and the experts already resident compute while the misses are delivered.
- **Host tier and lookahead.** The host tier reads through `io_uring` and `O_DIRECT` and
  prefetches the next layer's experts from a routing lookahead.
- **Deterministic reduction.** Routed products are summed in fixed route order rather than with
  floating-point atomics, so a token's result does not depend on delivery order.
- **Verification rounding.** Target projections run one column at a time for 2 to 8 verified
  rows, so a speculative round rounds exactly as a plain step does.
- **Elastic workspace.** The pair-product workspace keeps only the decode rows mapped and lends
  the rest of its address range to the expert cache between prompts.
