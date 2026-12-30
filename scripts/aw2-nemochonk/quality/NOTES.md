# AW2 NemoChonk quality-first — working notes

Commission: `PROMPT-aw2-nemochonk-quality-first.md`. Target AW2 only. Work area on AW2:
`~/nemochonk-opt/quality/` (new). Mac staging: this directory.

## State at start (verified on AW2)
- Live server PID 1477637 (started Tue Dec 29 18:44), binary SHA-256 `17fe7ad271a6d9d5db1ab6aea787089d1537138ed8db7a764bed25d9c242d312`,
  `exactbanks.ninfer`, graft `t650_cf010.json`, `--prefill-chunk 256`, `NINFER_NANO_ONE_BANK=1`, port 8080.
- Source `~/ninfer-lab/src/ninfer-stq-graft` clean at `b5caf345b`.
- The live server was stopped for this work at 19:30 on Dec 30 (authorized by the commission).

## What the reference is
`ref_exact.json` / `ref_exact_own.json` were produced by the upstream master binary
(`ninfer-serve.master`, base `411d171a0`) on the 3090 with the Unbound MXFP4 artifact,
`--expert-residency disk --max-context 65536 --spec none --prompt-logprobs`, no graft, no
`--kv-dtype` (Mistral 5's automatic KV is the lossless E4M3 form), default prefill chunk
(4096 for host/disk experts, halved while memory is short).

## Artifact facts
- Unbound MXFP4 file: routed experts `gguf_mxfp4`, embeddings BF16, text dense tensors
  `bf16_c12_g256` (lossless) or BF16, plus 112 `qscale_weight` tensors no engine code reads.
- `exactbanks.ninfer`: same experts and embeddings, dense tensors and head `stq5_row_bf16`.
- `dense6.ninfer`: same, dense tensors and head re-encoded from the Unbound source at six bits.
- The qscale matrices are not on the E4M3 grid (about 6 % of values exact), so they are not a
  lossless 8-bit form.
- STQ5 dense tensors differ from the source by about 4.1 % relative Frobenius error
  (`werr.py`, CPU).

## Engine limits found
- Dense STQ decode kernels accept 2..6 bits only (`src/ops/linear/stq/orbit_vector.cu`).
- Mistral 5 dense matrices: BF16 words, `bf16_c12_g256`, MXFP8 or STQ (`projection.cu`); no
  GGUF-block dense path, and `--lm-head-q6` only applies to the qwen3_5 loader.
- A transfer bank holds a whole layer of uncached MXFP4 experts (1632 MiB); the expert cache
  shrinks as dense weights grow.

## Donor inventory (local material only)
- `schlambos/ninfer-nemochonk-3090` `aw2-stq-graft` `1b7470b71` (graft port), `f5d666600`
  (hybrid dispatch, one bank, single-token routing, STQ6 window), `b5caf345b` (packaging).
- `iamwavecut/ninfer-all` `411d171a0` (base, AW2 `~/ninfer-lab/src/ninfer-stq`).
- AW2 cheap-proven tree `a9907b0fe` (extracted tarball, no git):
  `src/models/mistral5/model.cpp` `bind_dense` and `projection.cu` `bits == 6 | 8` — a load-time
  6/8-bit requantization of the artifact's own dense words (`--dense-bits 6|8|mixed`).
  That build is what reached 97.07 % against the reference (ungrafted).
- `thehun927/cascade-sm86` (Sluice): no local clone on the Mac or AW2; not inspected.
- schllm: out of scope; only the project records were read.

## Findings

### Where the disagreement with the reference is (base256, ungrafted exactbanks, chunk 256)
- 95.81 % corpus (37,238/38,866), 96.04 % own answers; the grafted run measured 95.93 % / 96.12 %.
- The logprobs are BF16: margins between the first and second choice are multiples of 1/16 nat
  (0.0625, the BF16 step for logits in [16, 32)). 834 positions (2.1 %) have an exact tie and
  230 more differ by one step; agreement there is 56.7 % and 50.9 %, so about 1.3 % of all
  positions are lost to tie-breaking whatever the weights are.
- Positions with a margin of 1.0 nat or more (71.6 % of them) agree 99.98 %.
- The reference's choice is the test's second choice at 85.3 % of the differences, third at
  11.9 %, outside the test's five at 0.4 % (7 positions).
- With STQ6 dense (`dense6_plain`, chunk 128) the differences fall from 4.19 % to 3.04 %. If the
  flips grow with the square root of the sum of squares of a dense-weight term and an
  engine-path term, the engine term is about 0.77 of the STQ5 weight term, which puts exact dense
  weights at about 97.4 % on this path.

### Prefill chunk size does not move the scored predictions
- `--prefill-chunk 4096` (the engine halved it to 2048 rows a chunk, spans of 8192) gave exactly
  the same result as chunk 256 in every count: 95.81 % (37,238/38,866), own 96.04 %
  (22,508/23,437), the same mean NLL, the same margin buckets and the same rank counts.
- So the reference's default chunk is not a source of the disagreement, and the live chunk can be
  chosen for memory and speed alone. The remaining chunk 128 run and the all-GPU expert run are
  queued to confirm the two other candidates (narrow chunks, CPU expert arithmetic).

### Weight error of the STQ5 dense tensors (relative Frobenius, `werr.py`)
| kind | tensors | mean | max |
|---|---|---|---|
| ffn/ffn w1, w2 | 8 | 5.38 % | 6.20 % |
| attention/indexer/wq_b | 8 | 5.36 % | 5.43 % |
| shared_experts w1 | 28 | 4.98 % | 5.13 % |
| attention wk / wv / wq | 40 each | 4.36–4.38 % | 5.25 % |
| routed_expert_down_proj | 28 | 4.36 % | 5.04 % |
| attention wo / wo_gate | 40 / 32 | 4.20 % / 4.19 % | 5.87 % |
| output head | 1 | 4.08 % | |
| shared_experts w2 | 28 | 3.61 % | 6.00 % |
| routed_expert_up_proj | 28 | 3.46 % | 3.73 % |

### The head is a small part of the dense weight error
- `headx.ninfer` (exact Unbound head, every other dense tensor at five bits), chunk 256:
  96.11 % corpus (37,353/38,866), 96.03 % own answers (22,507/23,437), mean NLL 1.4148 against
  1.4160 for five bits everywhere. It loaded with a 1432 MiB expert cache (2198 MiB before), so
  the exact head costs about 770 MiB of cache for +0.30 points.
- With the three points (five bits 4.19 % differences, exact head 3.89 %, six bits everywhere
  3.04 %) and flips growing with the square root of a dense-weight variance plus an engine-path
  variance, the head is about 22 % of the dense variance and the engine-path variance is about
  0.58 of the five-bit dense variance. That puts exact dense weights at about 97.5 % and six
  bits plus an exact head at about 97.1 % on this path: the dense lever is nearly spent at six
  bits, and what remains is mostly engine path (about 1.2 points) and BF16 ties (about 1.3).

### Six-bit dense at chunk 256
- `dense6.ninfer` (every dense tensor and the head re-encoded from the Unbound source at six
  bits), ungrafted, chunk 256: 96.83 % corpus (37,635/38,866), 96.98 % own answers
  (22,729/23,437), mean NLL 1.4154 corpus and 0.4366 own; expert cache 1706 MiB.
- Five bits everywhere, same flags: 95.81 % / 96.04 %, NLL 1.4160 / 0.4404, cache 2198 MiB.
- The earlier chunk-128 run of the same artifact gave 96.96 % / 96.88 %, so the two chunks differ
  by less than the tie noise (about 48 positions of 38,866).
- SHA-256 `6ec91bb8b4f78a51ee7fcae926f7cce560b8f93f7c7d5e2f25a563a96877e977` (already in
  `conversions.sha256` of the pushed package).

### CPU expert arithmetic matches the GPU
- `--expert-dma-share 1` (every cache miss copied to the GPU, none computed on the CPU), same
  artifact and flags as base256: 95.81 % corpus (37,238/38,866, the same count) and 96.04 % own
  answers (22,509 against 22,508), mean NLL 1.4159 against 1.4160.
- So the CPU/GPU split of expert misses is not a source of the disagreement; one position in
  23,437 differs.

### The reference's launch flags do not move it either
- The same artifact under the reference's own flags on AW2 (`--expert-residency disk
  --max-context 65536 --spec none`, no device profile, no structured output, both transfer
  banks, effective chunk 2048): 95.81 % corpus (37,238/38,866, the same count as base256) and
  96.04 % own answers (22,509).
- Without an explicit profile the engine ignored the stale entry in
  `~/.cache/ninfer/device-profiles.json` (calibrated for route catalog `1e4394a8…`, this build's
  is `e41fb20c…`), recalibrated routes and wrote a new entry there at 20:26. The earlier file is
  kept as `quality/device-profiles.home-before-refflags.json`.
- So prefill chunk, CPU expert arithmetic, launch flags and the device profile are all ruled out.
  What is left of the engine-path term is the hardware the reference ran on (RTX 3090, sm_86)
  against this one (RTX 4070 Laptop, sm_89), which cannot be changed here.

### Baseline on the fresh material (live configuration: five-bit dense, STQ3-fitted graft)
- Earlier 65 questions: 58 prefix, 56 contains with the graft; 57 and 54 without it.
- Fresh 86 questions: 79 prefix, 81 contains, the same with and without the graft.
- Fresh-text perplexity (15,345 positions): 1.697903 NLL (PPL 5.462482) with the graft,
  1.698898 (5.467917) without.
- Graft holdout (12,276 positions): 1.506621 (PPL 4.511460) with the graft, 1.507550 (4.515654)
  without; the grafted figure is the one the frontier recorded.
- Speed, `bench_quick.py` 2 x 400: mean of medians 52.39 tok/s (min 50.6, max 54.3),
  expert hit 51.2 %, 1,094 slots, 332.1 GiB moved, 464,614 CPU routes.
- Similarity with top-5 logprobs: 95.81 % corpus (37,237/38,866), 96.02 % own answers.
- The decode path does not always choose what the scoring path would: over two 300-token
  generations the decoder's token differed from the teacher-forced first choice at 8 and 12 of
  299 positions.
- Graft on the 151 question prompts: 2,257 evaluated rows, 366 fires (16.2 %), mean active gate
  0.322.
- Note on measurement: dumps taken with `logprobs=5` and with `logprobs=1` break BF16 ties by a
  different order, so counts can differ by a few dozen positions between the two (the earlier
  frontier numbers used one logprob). All runs of this work use `simdump5.py`.

### The calibration's alpha scale (a mistake of mine, and its correction)
- The existing STQ3 plan sets `alpha_full x m_act = 0.58616` at every tau (24.408 x 0.024015,
  4.5397 x 0.129118, 2.44721 x 0.239521, 1.57771 x 0.371525, 1.16509 x 0.5031), so
  `alpha = strength x 0.58616 / m_act`.
- My first refit built its own grid with `alpha = strength x m_act x 1000`, which agrees with that
  only at tau 0.96 and is 28x to 430x too strong below it. Its tau 0.8 runs scored 1.639 to
  1.816 NLL against 1.518 ungrafted. Those runs were discarded (`refit_dense6.aborted.log`).
- The refit now reuses the existing fifteen manifests and selects by dev NLL. The dense6 trace
  behind that choice is in `runs/margins_dense6.txt`.
- The perplexity tool refuses a non-empty output directory. The restarted refit's dev base and
  trace runs failed for that reason and read the first attempt's reports; `refit.py` now clears
  the directory first and `queue6.sh` redoes those two runs after the measurements.

### Graft refit on the six-bit artifact (dev NLL, 25,575 positions; ungrafted 1.518001)
| point | tau | alpha | dev NLL |
|---|---|---|---|
| t960_cf010 | 0.96 | 2.440821 | 1.517853 |
| t960_cf025 | 0.96 | 6.102052 | 1.517445 |
| t960_cf050 | 0.96 | 12.204104 | 1.519038 |
| t800_cf010 | 0.80 | 0.453970 | 1.517959 |
| t800_cf025 | 0.80 | 1.134925 | 1.518017 |
| t800_cf050 | 0.80 | 2.269850 | 1.517835 |
| **t650_cf010** | 0.65 | 0.244721 | **1.517445** |
| t650_cf025 | 0.65 | 0.611803 | 1.518334 |
| t650_cf050 | 0.65 | 1.223607 | 1.519164 |
| t500_cf010 | 0.50 | 0.157771 | 1.517914 |
| t500_cf025 | 0.50 | 0.394428 | 1.517610 |
| t500_cf050 | 0.50 | 0.788855 | 1.518232 |
| t150_cf010 | 0.15 | 0.116509 | 1.517575 |
| t150_cf025 | 0.15 | 0.291273 | 1.517648 |
| t150_cf050 | 0.15 | 0.582545 | 1.522073 |
| vertex (tau 0.65) | 0.65 | interpolated | 1.517986 |

- Selected: `t650_cf010` (tau 0.650, alpha 0.244721), the manifest the STQ3 fit selected. The
  vertex between the bracketing strengths was worse, so it was not taken.
- Holdout controls (12,276 positions): off 1.504920 (PPL 4.503795), on 1.504785 (4.503187),
  shuffled 1.505295 (4.505481). The graft helps by 0.000135 and the shuffled control is worse
  than leaving it off, so the gain comes from the donor rows and not from the injection itself.
- The "on" figure is the one the earlier frontier recorded for the six-bit artifact with this
  manifest (1.504785), so the refit reproduces it.

### Final configuration against the baseline (both with graft `t650_cf010`, chunk 256, today)
| measurement | five-bit dense (previous live) | six-bit dense (new live) |
|---|---|---|
| similarity, corpus | 95.81 % (37,237/38,866) | 96.68 % (37,574/38,866) |
| similarity, own answers | 96.02 % (22,506/23,438) | 96.96 % (22,724/23,437) |
| mean NLL on the reference texts, corpus / own | 1.4153 / 0.4406 | 1.4142 / 0.4363 |
| fresh-text perplexity (15,345 positions) | 5.462482 | 5.457758 |
| graft holdout perplexity (12,276 positions) | 4.511460 | 4.503187 |
| earlier 65 questions, prefix / contains | 58 / 56 | 56 / 54 |
| fresh 86 questions, prefix / contains | 79 / 81 | 79 / 81 |
| speed, mean of medians (`bench_quick.py` 2 x 400) | 52.39 tok/s | 49.28 tok/s |
| expert cache / slots / hit rate | 1,860 MiB / 1,094 / 51.2 % | 1,368 MiB / 940 / 47.3 % |
| decode choice equals scored first choice | 291 and 287 of 299 | 286 and 293 of 299 |

- The three items whose grading differs on the earlier 65 questions: Burundi (the five-bit
  build with the graft answers Gitega, the six-bit build answers Bujumbura, a real regression);
  the SI unit of resistance (both answer ohm, the six-bit build phrases it past the grader's
  eight-word window); PyTorch softmax (the six-bit build answers `torch.nn.functional.softmax`,
  a different valid function). No item of the fresh 86 changed grading.
- On the six-bit build the graft changes neither question set (56/54 and 79/81 with and without
  it) and costs 0.15 points of agreement with the reference (96.83 % ungrafted, 96.68 % grafted),
  while still improving holdout NLL by 0.000135.
- With every expert miss on the GPU the decode-versus-scoring agreement is 287 and 293 of 299,
  so the decode path's divergence does not come from CPU expert products.

## Measurements in progress
- `batch1.sh`: ungrafted `exactbanks` at chunk 256, 4096, 2048, 1024, 128 and with
  `--expert-dma-share 1`, each scored against the reference with top-5 logprobs (`margin.py`).
- `werr.py`: per-tensor relative weight error of every STQ5 dense tensor.

## Fresh evaluation material (fixed before any scoring)
- `fresh/fresh_questions.jsonl`, 86 questions (44 factual, 19 code, 12 math, 11 prose),
  SHA-256 `bf13cda931dc18330578a024c974b1bda843bbfbc6732fbd9472ad80b67359cd`.
- `fresh/data/*/*.txt`, 10 texts of 5,000 characters (Wikipedia en/zh, arXiv abstracts, CPython),
  `fresh/manifest.json` SHA-256 `5a6740af2c9bf54140fd29e8512e8f102b747a19923f2b6bcd6d8dfdcc586aab`.
- Checked against 50 earlier files (344,524 windows of 60 characters): no shared window; no
  repeated question (one answer string, "12", coincides with an earlier item's answer).
