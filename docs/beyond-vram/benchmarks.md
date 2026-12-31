# NBV benchmarks

These are single-user measurements from the NInfer - Beyond VRAM (NBV) test machines
([hardware](hardware.md)). They are historical observations of specific builds and artifacts, most
of them run once. Each table names the model variant, card, quantization, drafting, workload and
statistic. Results for different models or workloads are not comparable with each other, and none
of them is a ranking.

"Decode tok/s" means generated tokens divided by the time after the first token, unless a row says
otherwise. Speculative decoding (drafting) counts accepted tokens, so its numbers depend on the
prompt and on draft acceptance.

## Reproducibility

| Result | Build | Public? |
|---|---|---|
| NemoChonk Preview, RTX 3090 | `23fd66cc0` on `exp/hy41-opt`, merged into `nemochonk-3090` | Yes |
| Unbound six-bit dense, RTX 4070 Laptop | `f5d666600` source on `aw2-stq-graft` | Source yes; the branch records that the measured binary was built before the commit from a tree with the same source |
| Qwen4, RTX 2060 Mobile | `22bca9292` on `exp/qwen4-g7-opt` | Yes; the artifact is a local repack, with its recipe on the branch |
| Qwen4, RTX 4070 Laptop, 156.3 tok/s | `4082e8332` (local) | No. The public `aw2-qwen4-max-throughput` is `8a4361b40` |
| Muse Glimmer 1.5 30B, RTX 4070 Laptop | `bc4d52dd5` on `glimmer-aw1-ada-native` | Yes |
| Hy4.1 Flash Candidate D, RTX 3090 | `1b4b29d1b` (local) | No |

The harnesses are on their branches: `bench_quick.py` under
[`scripts/aw2-nemochonk/nemochonk-opt/`](https://github.com/schlambos/ninfer-beyond-vram/tree/aw2-stq-graft/scripts/aw2-nemochonk/nemochonk-opt),
the Qwen4 workload requests and client under
[`scripts/g7-qwen4/eval/`](https://github.com/schlambos/ninfer-beyond-vram/tree/exp/qwen4-g7-opt/scripts/g7-qwen4/eval),
and the Glimmer replay client under
[`tests/models/muse_glimmer_aw1/`](https://github.com/schlambos/ninfer-beyond-vram/tree/glimmer-aw1-ada-native/tests/models/muse_glimmer_aw1).
Some saved requests and reference outputs stayed on the test machines.

## Mistral 5 Nano 95B-A7B

### NemoChonk Preview on RTX 3090

`bench_quick.py`: five prompts (code, story, thinking, Chinese, French) × 2 rounds × 400 tokens,
greedy, drafting off, fresh server. Statistic: mean of the five category medians. Preview MXFP4 v4
artifact, 262,144-token context, the [launch flags](models/nemochonk.md#benchmark-launch) of the
original setup.

| Build | Code | Story | Thinking | Chinese | French | Mean of medians |
|---|---:|---:|---:|---:|---:|---:|
| `d9cc72060` | 104.95 | 104.70 | 100.85 | 106.75 | 105.75 | 104.60 |
| `23fd66cc0` | 108.70 | 111.55 | 109.40 | 115.20 | 112.95 | **111.56** |

Both runs were on the upgraded machine (Ryzen 9 3900X, DDR4-3000, PCIe 4.0), one run each. The
`d9cc72060` binary scored 93.40 on the same benchmark before the upgrade, so +11.20 tok/s came from
hardware and +6.96 from the newer engine.

Counter caveat: `d9cc72060` recorded zero file-backed expert misses. `23fd66cc0` recorded **42
file-backed misses with zero recorded miss-read bytes**. The counter for read bytes tracks
host-to-device expert bytes, so this does not prove that no physical NVMe reads happened.

Time to first token, Preview, build `df6139ffd`: 20.35 s at 64K and 70.08 s at 215K prompt tokens.
The earlier history of this configuration is in [NemoChonk](models/nemochonk.md#benchmark-history).

### Unbound on RTX 4070 Laptop

Same `bench_quick.py` (2 × 400, greedy, drafting off). Unbound with original MXFP4 routed experts,
BF16 embeddings, Engram graft on, one transfer bank, prefill chunk 256. Measured the same day:

| Dense weights and head | Mean of medians | Agreement with reference, corpus | Agreement, reference answers |
|---|---:|---:|---:|
| Five-bit STQ | 52.39 tok/s | 95.81% | 96.02% |
| Six-bit STQ (deployed) | **49.28 tok/s** | 96.68% | 96.96% |

Agreement is teacher-forced first-choice agreement with a clean MXFP4 reference produced by upstream
`411d171a0` on an RTX 3090 (38,866 corpus positions, 23,437 reference-answer positions). This is
Unbound, not Preview; do not compare it with the Preview table.

## Qwen4-35B-A3B

### RTX 2060 Mobile

Workload client `tools/bench.py` with saved requests, greedy, thinking off, MTP 7 drafts with
min-p 0.8 plus 8-gram lookup (7 drafts), INT8 KV, host experts and embeddings, disk n-gram table,
262,144-token context. Same `22bca9292` binary for both artifact columns. One request per workload.

| Workload (prompt / output tokens) | UD3.5 IQ2_S, stock Q5_K head | UD3.5 IQ2_S, Q6_K heads (deployed) |
|---|---:|---:|
| `short_prose_1024` (51 / 1,024) | 75.67 | **74.21** |
| `short_code_384` (372 / 384) | 77.28 | 73.80 |
| `med_2k_384` (2,027 / 384) | 65.16 | 62.36 |
| `med_9k_384` (10,495 / 384) | 65.50 | 60.77 |
| `arch_32k_512` (38,098 / 512) | 56.72 | 60.43 |
| `arch_65k_512` (77,481 / 512) | 54.12 | 53.43 |
| `arch_131k_1024` (154,369 / 1,024) | 54.86 | 54.69 |

The Q6_K-head artifact was chosen for quality, not speed; it is slower on most short workloads.

### RTX 4070 Laptop

Same workload names and drafting, GSQ-RCO IQ3_XXS Uncensored artifact, build `4082e8332` (local, not
on GitHub): short prose 141.7, **short code 156.3**, 2K 124.8, 9K 142.3, 32K 113.0, 65K 111.3,
131K 104.1 tok/s.

The public branch `aw2-qwen4-max-throughput` (`8a4361b40`) reported a **202.755 tok/s median** over
a different 32-case mix (coding, documents, generation, reasoning, tools) with the same artifact.
That is a median of per-request rates on mostly short requests, so it is not comparable with the
single-workload figures above.

## Muse Glimmer 1.5 30B on RTX 4070 Laptop

Replay of 14 saved requests; UD-Q4_K_XL text weights with a 3/4-bit STQ DFlash2 drafter; layers'
FFNs computed partly on the CPU. Build `bc4d52dd5` against its parent `efa7bdd0c`:

| Statistic | `efa7bdd0c` | `bc4d52dd5` |
|---|---:|---:|
| Sustained 1,024-token request, model-generated tokens only | 24.58 | **26.77** |
| Same request, replay script's convention (includes inserted control tokens) | 25.20 | 27.44 |
| Median decode, generated tokens only | 32.48 | 32.84 |
| 14-request wall time | 143.77 s | 135.53 s |

Four-window perplexity was identical (6.815078). The live configuration uses opt-in lenient draft
acceptance, which changes outputs; see [Glimmer](models/glimmer.md#quality).

## Hy4.1 Flash Candidate D on RTX 3090 (experimental)

Mean server decode across six workloads: previous Q4 deployment 21.528 tok/s, Candidate D
**31.265 tok/s**. The gain combines engine and model changes. Prefill at about 9K tokens fell from
890 to 718 tok/s, and perplexity on fresh text was 2.23% worse than original Q4 on the same engine.
Source `1b4b29d1b` is not public. Details: [Hy4.1](models/hy41.md).

[Back to the NBV overview](../../README.md)
