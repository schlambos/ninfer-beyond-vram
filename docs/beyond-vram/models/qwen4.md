# Qwen4-35B-A3B on NBV

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) is a 35B-total, 3B-active MoE
with 256 routed experts of width 512 per layer, eight per token, plus an MTP block and a hashed n-gram
table. Upstream runs it as a form of Qwen3.8-Flash-Next; see upstream's
[Qwen4-35B-A3B guide](https://github.com/schlambos/ninfer-beyond-vram/blob/exp/qwen4-g7-opt/docs/qwen4-35b-a3b.md).

NInfer - Beyond VRAM (NBV) has two Qwen4 branches, one per card:

| Branch | Card | Artifact | Implementation |
|---|---|---|---|
| [`exp/qwen4-g7-opt`](https://github.com/schlambos/ninfer-beyond-vram/tree/exp/qwen4-g7-opt) | RTX 2060 Mobile 6 GB, PCIe 3.0 x8 | Unsloth UD3.5 IQ2_S with Q6_K target and proposal heads (local repack) | `22bca9292` |
| [`aw2-qwen4-max-throughput`](https://github.com/schlambos/ninfer-beyond-vram/tree/aw2-qwen4-max-throughput) | RTX 4070 Laptop 8 GB, PCIe 4.0 x8 | GSQ-RCO IQ3_XXS Uncensored (published WaveCut artifact) | `8a4361b40` |

Both branches fork upstream at `3b73fee31`. `exp/qwen4-g7-opt` also carries the AW2 `sm_89` work
(cherry-picked as `e392c3257` and `637672d55`) and adapts it for Turing.

## RTX 2060 Mobile

### What the branch changes

- **Turing proxy head (`ea961114c`).** The Q6_K proxy LM head's `m16n8k32` INT8 MMA becomes four
  `m8n8k16` steps for `sm_75`, and the `sm_89` MoE down-row decode kernel is enabled on compute 7.5.
- **Continuation-aware expert cache (`b687f484d`).** Ported from capy-flash: lent-bank refill,
  deferred admission of a new prompt, L2 prefetch retiming and balanced prefill tails.
- **UD3.5 conversion (`92e22f847`).** Converts Unsloth's first GGUF shard while reusing an existing
  `.ninfer` n-gram table, and decodes Q5_1 Engram rows.
- **Precision and proposal path (`22bca9292`).** Replaces the stock Q5_K output head with Unsloth's
  same-release Q6_K head bytes (copied, not requantized), keeps target scoring on the full head, and
  limits the INT8 proxy to greedy MTP proposals. Measured per-width schedules replace fixed ones.

The branch's [attribution file](https://github.com/schlambos/ninfer-beyond-vram/blob/exp/qwen4-g7-opt/scripts/g7-qwen4/QWEN4-INTEL-SPEED-ATTRIBUTION.md)
lists every donor inspected and why each was used or rejected.

### Build, convert and run

[`scripts/g7-qwen4/README.md`](https://github.com/schlambos/ninfer-beyond-vram/blob/exp/qwen4-g7-opt/scripts/g7-qwen4/README.md)
has the exact CUDA 13.4 build, the pinned Hugging Face revisions, `convert.sh` and the checksums.
The head repack is `scripts/g7-qwen4/repack_tensors.py`. The launch flags that produced the results:

```bash
./build/apps/ninfer-serve <artifact>.ninfer \
  --ngram-table Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --ngram-residency disk \
  --model-id Qwen4-35B-A3B --max-context 262144 --max-concurrency 1 --kv-dtype int8 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output --device-profile auto
```

On the 32 GB test machine the server's resident memory was about 23 GiB with these settings.

### Results

Short prose at 74.21 tok/s and the other workloads are in [benchmarks](../benchmarks.md#rtx-2060-mobile).
The Q6_K heads were chosen for prediction quality; with the stock head the same binary was slightly
faster on most short workloads (75.67 tok/s short prose). Drafts are still verified against the
full target head; the change is the head's precision (Q6_K instead of Q5_K), which is a model
change, not an engine speedup.

## RTX 4070 Laptop

### What the branch changes (`8a4361b40`)

- **Q6_K proxy head.** An INT8 tensor-core proxy pass selects candidates and an exact Q6_K pass
  rescores them, adapted from Basalt-Ada `7b1d1064f7`. Grammar masks, log-probabilities, penalties and
  wide sampling fall back to the exact full head.
- **VRAM reclamation on 8 GB.** Token embeddings and sequence snapshots in pinned host memory, a
  smaller logits buffer, one coalesced prompt-span loan and a bounded indexer workspace raised the
  expert cache from 2,948 to 4,792 MiB.
- **`sm_89` kernels.** Occupancy-aware MoE down-row decode, a one-pass shared Q8 up projection and
  a zero-shared-memory hyper-connection mix.
- **Overlap and cooling.** A separate commit stream overlaps GDN folding, PLE advance and KV sealing
  with MTP drafting. Spin-waits use `waitpkg` (`umwait`) on CPUs that have it.

The branch reported bit-exact outputs against its parent on a 32-case mix and identical four-window
perplexity (6.830017).

### Results

The branch's own 32-case mix reported a 202.755 tok/s median decode. A later local build,
`4082e8332`, measured 156.3 tok/s on the short code workload shared with the RTX 2060 evaluation.
That build is not on GitHub. See [benchmarks](../benchmarks.md#rtx-4070-laptop) for both.

The deployment used the same drafting, KV and residency flags as the RTX 2060 launch above, with the
n-gram table on disk.

[Back to the NBV overview](../../../README.md)
