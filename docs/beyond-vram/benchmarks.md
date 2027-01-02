# NBV benchmarks

These are verified single-user measurements from the NBV test configurations
([hardware](hardware.md)). Each figure belongs to its own model, quantization, context, GPU/RAM
configuration and workload; results in different rows are not a ranking. "Decode tok/s" is
generated tokens divided by decode time after the first token, unless a row says otherwise.
Speculative decoding counts accepted tokens and depends on prompt and draft acceptance.

Provenance:

- RTX 3090 (Agnes 3.1 Pro, Mistral 5 Nano) and RTX 4070 Mobile (Agnes 3.1 Flash) figures were
  measured on `nbv-trunk` commit `b66513b85`, except where a row names an earlier verified record.
- RTX 2060 Mobile (Agnes 3.1 Flash, Inkling 2 Mini) figures are from the verified 2027-01-02 RTX
  2060 benchmark record.
- RTX 3070 figures are contributor-tested on the desktop RTX 3070 8 GB configuration and are labeled
  as such.

## Agnes 3.1 Pro — RTX 3090 24 GB + 64 GB DDR4

Configuration: `qwen4_exp`, EXL3 z256 + DFlash2 (3 drafts) + context lookup, 1,048,576-token
context, RTX 3090 24 GB, 64 GB DDR4-3000.

Six-prompt greedy suite on `nbv-trunk` `b66513b85`:

| Prompt | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|
| short | 50.53 | 233.69 |
| arithmetic | 60.08 | 104.71 |
| reasoning | 68.27 | 95.47 |
| prose | 59.65 | 101.19 |
| tool | 57.46 | 328.32 |
| long-12K | 63.72 | 1,801.00 |
| **Aggregate (first six)** | **60.44** | — |

Deeper retrieval record on the same configuration: 244,297-token prompt, prefill **1,057.9 tok/s**,
decode **33.67 tok/s**.

## Agnes 3.1 Flash — RTX 4070 Mobile 8 GB + 64 GB DDR5

Configuration: `qwen4_exp`, Mixed STQ + MTP (7 drafts) + context lookup, 1,048,576-token context,
RTX 4070 Mobile 8 GB, 64 GB DDR5.

- 60-task AutomationBench on the same hardware/configuration: average decode **80.2 tok/s**, average
  prefill **453.9 tok/s**, 23/60 tasks passed, largest prompt 361,757 tokens.
- `nbv-trunk` warm-probe medians (repeats 2–3): short reasoning **65.66**, short code **85.10**,
  2K filler **84.14**, 12K filler **75.65**, JSON/toolish **77.78 tok/s**. First-pass 12K prefill was
  **2,658 tok/s**.
- Long-context decode on the same configuration: **70.94 tok/s @ 32K**, **61.95 @ 100K**, **61.72 @
  250K**.

## Agnes 3.1 Flash — RTX 2060 Mobile 6 GB + 32 GB DDR4

Configuration: `qwen4_exp`, Mixed STQ + MTP + context lookup, 262,144-token context, RTX 2060
Mobile 6 GB, 32 GB DDR4.

- Matched workload set: mean decode **35.15 tok/s**.
- 54.5K-context decode: **32.6 tok/s** server.
- Counting suite: **63.95 tok/s** wall / **96.2 tok/s** server.
- Prefill: **647.2 / 643.0 / 640.5 / 603.5 tok/s** at 10K / 43K / 54K / 121K.

## Mistral 5 Nano 95B-A7B / NemoChonk Unbound — RTX 4070 Mobile 8 GB + 64 GB DDR5

Configuration: `mistral5`, STQ6 dense + MXFP4 routed experts + MTP (2 drafts) + context lookup,
262,144-token context, RTX 4070 Mobile 8 GB, 64 GB DDR5. Six greedy requests matched the prior build
6/6 exactly on `nbv-trunk` `b66513b85`.

| Request | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|
| smoke | 78.31 | 122.82 |
| parallel tools | 76.69 | 244.60 |
| code | 68.30 | 192.76 |
| prose | 66.10 | 187.45 |
| edit | 79.13 | 197.51 |
| 10K needle | 70.93 | 562.12 |
| **First six aggregate** | **71.66** | — |

## Inkling 2 Mini — RTX 2060 Mobile 6 GB + 32 GB DDR4

Configuration: `inkling2`, UD-IQ4_XS + DSpark (3 drafts, min-p 0.5) + 8-gram context lookup,
131,072-token context, host expert/embedding residency, RTX 2060 Mobile 6 GB, 32 GB DDR4. Seven
greedy workloads:

| Workload | Prompt tokens | Output tokens | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| arithmetic | 27 | 45 | 34.66 | 70.75 |
| chat | 25 | 145 | 32.67 | 65.67 |
| tool | 123 | 58 | 28.56 | 42.67 |
| needle 1.4K | 1,432 | 103 | 35.36 | 282.99 |
| needle 4.7K | 4,666 | 71 | 42.91 | 376.11 |
| needle 32K | 32,001 | 71 | 36.08 | 468.69 |
| needle 65K | 65,034 | 71 | 29.33 | 374.74 |

## InfiX-V1-preview — RTX 3090 24 GB + 64 GB DDR4

Phase 0 used the [unified server](models/infix-v1.md) on `2bc84e04b` with the original
BF16 / FP32 / MXFP4 weights, a 4,096-token context, one slot, BF16 KV and greedy sampling.
Requests explicitly selected their thinking mode. The engine allocated 696 MiB for KV,
717 persistent expert slots and two layer banks. Of the routed experts, 47,966 MiB were
pinned in RAM and 55,539 MiB remained file-backed on NVMe.
The server's token IDs matched the published tokenizer for all six rendered OpenAI prompts.
The first build enabled thinking on requests with no preference. `eb5cb64c8` restores the
template's default of direct answers.

The table reports uncached prompt tokens and generated tokens, including stop tokens. OpenAI
rates use the response's `timings` fields. The Anthropic row uses rounded server log rates.

| Prompt | Uncached / generated | Prefill tok/s | Decode tok/s | Result |
|---|---:|---:|---:|---|
| Arithmetic | 18 / 2 | 3.16 | 2.18 | `408` |
| Multi-turn chat (Anthropic) | 30 / 3 | 3.7 | 2.2 | `OTIS` |
| Python | 33 / 19 | 3.89 | 2.62 | Correct one-line odd-number filter |
| Probability, thinking enabled | 35 / 160 | 3.93 | 2.89 | Reached the output limit before the answer |
| Tool call | 293 / 45 | 8.40 | 2.42 | Parsed `get_weather` with `{"city":"Paris"}` |
| Tool result | 32 / 49 | 4.20 | 2.55 | Used the supplied 11°C and light rain; 338 cached tokens |
| Retrieval | 1,120 / 8 | 9.56 | 2.37 | Exact passcode `7F3Q-2291` in a 1,121-token prompt |

Across the six OpenAI calls, 1,531 uncached tokens took 182.72 seconds to prefill
(8.38 tok/s). The 277 decode intervals took 102.32 seconds (2.71 tok/s).
The seven requests together hit 134,491 of 980,720 expert routes (13.71%).
The expert delivery counters recorded 745.40 GB of physical reads and 1.55 TB
delivered to the GPU. The retrieval request alone took 120.08 seconds end to end.
NVMe traffic is a major cost on this configuration. GPU memory usage was 23,868 MiB
and the server's resident memory peaked at 49.47 GiB. An incremental build ran
alongside the tool and retrieval requests.

On the deployed build `eb5cb64c8`, the default arithmetic prompt matched the published
template and tokenizer exactly and returned `408`. Repeating the probability question with
a 512-token output budget produced the correct `3/10` in 309 tokens, including reasoning
(3.90 tok/s prefill, 2.72 tok/s decode). It added an explanation despite the fraction-only
instruction. Both follow-up requests are excluded from the aggregates above.

### Phase 2: tiered delivery, compact banks and long context

Phase 2 keeps the same artifact and the same BF16 / FP32 / GGUF-MXFP4 precision, and changes how
the routed experts reach the GPU. The configuration is the one in
[InfiX-V1](models/infix-v1.md#serve-on-a-desktop-rtx-3090-with-64-gb-of-ram): a 49 GiB exclusive
host tier seeded from a recorded routing profile, 32-slot compact banks for wide calls, a 33,792
token context with bounded BF16 rings for the sliding-window layers, and plain decoding.

| Prompt | Uncached / generated | Prefill tok/s | Decode tok/s | Result |
|---|---:|---:|---:|---|
| Arithmetic | 18 / 2 | 7.44 | 2.84 | `408` |
| Multi-turn chat (Anthropic) | 32 / 3 | 10.5 | 3.8 | `OTIS` |
| Python | 33 / 19 | 12.17 | 4.71 | Correct one-line odd-number filter |
| Probability, thinking enabled | 35 / 160 | 10.98 | 5.19 | Reached the output limit before the answer |
| Tool call | 293 / 45 | 37.66 | 3.54 | Parsed `get_weather` with `{"city":"Paris"}` |
| Tool result | 32 / 49 | 11.07 | 4.09 | Used the supplied 11°C and light rain; 338 cached tokens |
| Retrieval | 1,120 / 8 | 72.35 | 3.20 | Exact passcode `7F3Q-2291` in a 1,121-token prompt |

Across the six OpenAI calls, 1,531 uncached tokens took 34.5 seconds to prefill
(44.41 tok/s) and the 277 decode intervals took 61.2 seconds (4.53 tok/s), against 8.38 and
2.71 tok/s in Phase 0. The seven requests together hit 204,042 of 980,720 expert routes
(20.81%). The expert delivery counters recorded 424.39 GB of physical reads and 1.24 TB
delivered to the GPU, against 745.40 GB and 1.55 TB.

Repeating the probability question with a 512-token output budget produced `3/10` in 315
tokens (10.70 tok/s prefill, 4.43 tok/s decode), again with an explanation. A retrieval
prompt of 32,775 tokens returned the exact passcode `7F3Q-2291` in 687.2 seconds end to end
(48.10 tok/s prefill, 1.20 tok/s decode).

An `nsys` profile of the same Python request, before and after:

| Measure | Phase 0 | Phase 2 |
|---|---:|---:|
| Wall time | 16.34 s | 6.98 s |
| GPU kernel time | 6.18 s | 1.45 s |
| Host-to-device copy time | 4.14 s | 4.45 s |
| Overlap of kernels and copies | 0.27 s | 1.16 s |
| CPU time | 29.8 s | 10.4 s |
| NVMe read | 63.5 GB | 30.6 GB |
| NVMe busy | 9.6 s | 4.5 s |
| Expert routes already resident | 18.0% | 31.6% |

The routed-expert kernels fell from 4.56 s to 0.48 s (`moe_gate_up_kernel`), 0.65 s to 0.24 s
(`moe_down_kernel`) and 0.55 s to 0.27 s (`router_topk_kernel`). Host-to-device copies are now
the largest single cost, at 113.3 GB delivered in 4.45 s.

### Phase 2: speculation and CUDA graphs

The DFlash2 sidecar, context-lookup drafting and CUDA graphs are implemented and measured. On
this machine they are not deployed, because verification reads several times the experts of a
plain step and expert delivery, not compute, sets the pace. Decode tok/s on four greedy
prompts of 35 to 39 tokens:

| Configuration | Python | Copy | Arithmetic | Reasoning (64 tokens) |
|---|---:|---:|---:|---:|
| Plain decoding | 4.70 | 4.51 | 2.79 | 4.79 |
| CUDA graphs | 4.63 | 4.44 | 2.80 | 4.80 |
| Context lookup only | 4.63 | 4.86 | 2.58 | 4.36 |
| DFlash2 + lookup + graphs | 3.66 | 3.99 | 2.11 | 3.50 |

DFlash2 accepted 13 of 18, 28 of 35 and 44 of 58 drafts on three of those prompts. Loading the
drafter also costs 3.1 GiB of VRAM, which the expert cache gives up. Each figure is a single
run; these short prompts vary by up to about 15% between runs of the same configuration.

### Phase 2: exactness

Greedy decoding on this family is not bit-reproducible, in either phase. Repeating one
identical 64-token reasoning request three times in one Phase 0 process diverged at token 37 on
two of the three runs; the Phase 2 build diverged at token 53 on one of three. Two Phase 2
processes in the same configuration differ by up to 0.005 nats on 10 of 32 generated-token
log-probabilities, with identical tokens.

Every configuration produced identical token streams on the Python (19 tokens), copy (34) and
arithmetic (3) prompts: the Phase 0 binary, plain decoding on the Phase 2 build, the
speculative configuration and the deployed configuration. On the reasoning prompt all four
diverged from one another after 37 to 53 tokens, and all reached the same answer.

Teacher-forced scoring of the same 101-token sequence shows the Phase 2 kernels are not
bit-identical to Phase 0: 67 of 100 scored positions differ, by up to 0.346 nats, with one
position whose top candidate set differs. The fixed-order route sum and the parallel router
replace Phase 0's atomic accumulation, which changes the last bits. Verification rounds and
CUDA graphs each differ from plain decoding on the same build by up to 0.093 and 0.055 nats.
All three kept the greedy tokens of every prompt measured, but none is bit-exact, so the
deployed configuration uses plain decoding only.

## Contributor-tested — Desktop RTX 3070 8 GB

Contributor-tested on a desktop RTX 3070 8 GB (`sm_86`), AMD Ryzen 7 7800X3D (Zen 4 AVX-512),
PCIe 4.0 x16, DDR5 (≥64 GB; exact capacity/speed unverified). These are not fleet measurements.

### Agnes 3.1 Flash (`stq4`, MTP, 100% lossless bit-exact vs plain)

| Metric | 4K | 32K | 128K | 256K |
|---|---:|---:|---:|---:|
| Decode (tok/s) | 82.8 | 76.7 | 73.7 | 74.4 |
| Prefill (tok/s) | 3,186 | 3,081 | 2,850 | 2,642 |

- Code edit: **134.8–145.8 tok/s**; prose: **71.7–76.5 tok/s**.
- ~**4.3 GiB** VRAM expert cache; **20/24** behavior gate (0 hallucinations).

### Mistral 5 Nano 95B-A7B / NemoChonk Unbound (`dense6`, 128K, zero-VRAM shortlist MTP-2, 100% lossless bit-exact vs plain)

- Decode: **78.2 @4K**, **82.3 @32K**, **71.4 @128K** tok/s.
- Code edit: **81.6 tok/s** (**90.0 tok/s** with `ngram8`); prose: **76.8 tok/s**.
- Prefill: **580 / 608 / 605 tok/s** at 4K / 32K / 128K with `--prefill-chunk 1024`.
- **7,723 MiB** peak VRAM / **47.8 GiB** host RSS; **23/24** behavior gate (24/24 capable,
  0 hallucinations).

### Mistral 5 Nano 95B-A7B / NemoChonk Unbound — 256K plain (no MTP)

- Decode: **72.3 / 71.2 / 63.8 / 62.4 tok/s** at 4K / 32K / 128K / 256K.
- Prefill: **582–613 tok/s**.
- **7,742 MiB** peak VRAM / **46.9 GiB** host RSS.

### Qwen4-35B-A3B (MTP)

- Decode: **121.6 / 122.9 / 115.0 / 120.7 tok/s** at 4K / 32K / 128K / 256K; code edit
  **252.9–273.5 tok/s**.
- Prefill: **4,500 / 4,482 / 4,093 / 3,758 tok/s** at 4K / 32K / 128K / 256K.
- **7,713 MiB** peak VRAM / **18.8 GiB** host RSS; **23/24** behavior gate (0 hallucinations).

### Looped-Qwen4 (`T=3`, 72L, MTP)

- Decode: **76.5 / 76.9 / 74.7 tok/s** at 4K / 32K / 128K; code edit **148.7–156.7 tok/s**.
- Prefill: **2,433 / 2,396 / 2,180 tok/s** at 4K / 32K / 128K.

## Other compiled families

`gemma4`, `hy4_flash`, `xing4_1_flash`, `raon1` and `muse_glimmer`
compile in `nbv-trunk`; none has a live-verified trunk speed claim here. See
[model support](model-support.md).

[Back to the NBV overview](../../README.md)
