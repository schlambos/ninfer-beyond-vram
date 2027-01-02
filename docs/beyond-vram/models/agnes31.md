# Agnes 3.1 on NBV

Agnes 3.1 Pro and Agnes 3.1 Flash run on `nbv-trunk` through the `qwen4_exp` family with native
EXL3 / OrbitQuant STQ execution, long-context KV paging, and exact speculative decoding. Weights are
not stored in Git; the tested artifacts are conversions of the published Agnes 3.1 checkpoints.

## Agnes 3.1 Pro

**Tested configuration:** EXL3 z256 experts + DFlash2 (3 drafts) + context lookup, 1,048,576-token
context, desktop RTX 3090 24 GB + 64 GB DDR4-3000.

**Verified results** (greedy six-prompt suite and deep retrieval; full tables in
[benchmarks](../benchmarks.md)):

- Six-prompt aggregate decode **60.44 tok/s** (short 50.53, arithmetic 60.08, reasoning 68.27,
  prose 59.65, tool 57.46, 12K 63.72).
- Prefill **1,801 tok/s** at 12K; **1,057.9 tok/s** on a 244,297-token retrieval prompt (decode
  33.67 tok/s).

**Tested launch pattern:**

```bash
./build/apps/ninfer-serve <Agnes-3.1-Pro-EXL3-z256-DFlash2>.ninfer \
  --embedding-residency host --expert-residency disk --expert-dma-share 1 \
  --ngram-table <Agnes-3.1-Pro-ngram-bf16>.ninfer \
  --ngram-io mmap --ngram-io-depth 512 --host-kv-mib 256 \
  --kv-resident 16384 --qsa-indexer-dtype int8 \
  --max-context 1048576 --max-concurrency 1 \
  --expert-profile <routing-profile.prof> \
  --spec dflash2 --draft-tokens 3 --ngram-draft-tokens 0 \
  --lookup-ngram 3 --lookup-draft-tokens 7 \
  --model-id Agnes-3.1-Pro --host 127.0.0.1 --port 8080
```

## Agnes 3.1 Flash

**Tested configurations:** Mixed STQ experts + MTP (7 drafts) + context lookup.

- **Laptop RTX 4070 Mobile 8 GB + 64 GB DDR5:** 1,048,576-token context.
- **Laptop RTX 2060 Mobile 6 GB + 32 GB DDR4:** 262,144-token context.

**Verified results:**

- RTX 4070: 60-task AutomationBench average decode **80.2 tok/s**, average prefill **453.9 tok/s**;
  trunk warm-probe medians **65.66–85.10 tok/s**; long-context decode **70.94 / 61.95 / 61.72
  tok/s** at 32K / 100K / 250K; first-pass 12K prefill **2,658 tok/s**.
- RTX 2060: matched-workload mean decode **35.15 tok/s**; 54.5K-context decode **32.6 tok/s**
  server; counting suite **63.95 tok/s** wall / **96.2 tok/s** server; prefill **647.2 / 640.5 /
  603.5 tok/s** at 10K / 54K / 121K.

**Tested launch pattern for the 8 GB RTX 4070 (1M context):**

```bash
./build/apps/ninfer-serve <Agnes-3.1-Flash-MixedSTQ>.ninfer \
  --ngram-table <Qwen4-35B-A3B-ngram-table-BF16>.ninfer \
  --model-id Agnes-3.1-Flash --host 127.0.0.1 --port 8080 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --ngram-residency disk --kv-dtype int8 --qsa-indexer-dtype bf16 \
  --reasoning-loop conclude --max-context 1048576 --max-concurrency 1 \
  --spec mtp --draft-tokens 7 --draft-min-p 0.9 \
  --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output --device-profile auto \
  --expert-profile <routing-profile.json>
```

**Tested launch pattern for the 6 GB RTX 2060 (262K context):**

```bash
./build/apps/ninfer-serve <Agnes-3.1-Flash-STQ>.ninfer \
  --ngram-table <Qwen4-35B-A3B-ngram-table-BF16>.ninfer \
  --ngram-residency disk --model-id Agnes-3.1-Flash \
  --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 1 \
  --kv-dtype int8 --kv-resident auto \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 \
  --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output --device-profile auto \
  --device-profile-path <device-profiles.json>
```

Keep pinned host memory available (`LimitMEMLOCK=infinity` / `ulimit -l unlimited`). Adjust
paths and device-profile files for your installation.

[Back to the NBV overview](../../../README.md)
