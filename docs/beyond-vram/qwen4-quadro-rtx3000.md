# Qwen4-35B-A3B on Quadro RTX 3000 Mobile 6 GB (`sm_75`) — `exp/qwen-precision`

This branch (`exp/qwen-precision`) builds directly on
[NInfer - Beyond VRAM](https://github.com/schlambos/ninfer-beyond-vram) (NBV)'s Turing 6 GB Qwen4
branch `exp/qwen4-g7-opt` (`aa1c160c1` / `22bca9292`), adding `sm_75` kernel optimizations,
low-VRAM host-expert tuning, and dynamic batch-aware multi-stream speculative decoding for a 6 GB
mobile Turing workstation (`precision`, Quadro RTX 3000 Mobile / Max-Q + Intel Core i7-10750H).

All single-stream, multi-stream, quality/behaviour, and perplexity measurements below were taken on
the same host with identical model weights (`candidate-q6k-head.ninfer`, Unsloth Dynamic 3.5 IQ2_S
with repacked same-release Q6_K output & proposal heads, v3 BF16 n-gram table on disk) and warm
steady-state thermals against stock `bin-qwen4-intel-speed/ninfer-serve` (`aa1c160c1`).

---

## Test Machine & Build

- **GPU:** NVIDIA Quadro RTX 3000 Mobile / Max-Q (`TU106GLM`, Turing `sm_75`, 30 SMs, `5,752 MiB` total VRAM)
- **CPU / RAM:** Intel Core i7-10750H (6C/12T, AVX2, CometLake-H), 30 GiB usable RAM, 8 GiB swap
- **Storage:** Micron 2300 NVMe 256 GB (n-gram table read on demand from disk)
- **OS / Toolchain:** Linux, GCC `15.2.0`, CUDA `13.4.92` (`nvcc`), Ninja
- **CMake flags:**
  ```bash
  cmake -S . -B build/qwen4-g7-opt-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DNINFER_CUDA_PTX=OFF \
    -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=OFF -DBUILD_TESTING=ON
  ninja -C build/qwen4-g7-opt-sm75 ninfer ninfer-serve ninfer-perplexity
  ```

> **Critical laptop thermal / DPTF rule (`precision`):** Keep Intel HWP CPU governor on **`powersave`**
> with `energy_performance_preference=balance_performance`. Forcing `scaling_governor=performance`
> locks all 6 cores to 4.2 GHz during `CpuSpinPool` spin-waits, driving `B0D4` to `83 °C` (`TSKN 65 °C`)
> and triggering a Dell EC DPTF GPU power clamp that collapses decode **4.5× (`82 → 18 tok/s`)**.
> Restoring `powersave` + `balance_performance` drops `B0D4` to `61 °C` and immediately restores full
> `82–98+ tok/s` decode.

---

## Commit Stack on `exp/qwen4-g7-opt` (`aa1c160c1`)

Three minimal, isolated commits (all dead/negative experiments stripped; zero new include-boundary
violations in `scripts/check-include-boundaries.py`):

1. **`perf(gguf): sm_75 Strip4 T=8 MoE down-projection kernel and T=1 Q6_K staged shape`**
   (`src/ops/linear/gguf/ggml_bridge_vec.cuh`)
   - Adds `Strip4` strip-mining (`NINFER_DOWN_STRIP4_T8=1`, default on) to
     `moe_decode_down_rows_sm89_kernel` when `cc == 750 && T > 4`. Strip-mining `T=8` into ≤4 chunks
     avoids instantiating `run<8>()`, cutting per-thread registers and unlocking **3 waves/SM** on
     Turing (`+0.5 tok/s` pure bit-exact lossless on top of proxy+staging).
   - Extends `q6k_staged_shape` `{4, 4}` for `248,320 × 2,048` from `T = 2..3` to `T = 1..3`
     (`+2.9%` at `T = 1`, `+4.3%` at `T = 2`, `+5.4%` at `T = 3`, bit-exact on 30-SM `sm_75`).
2. **`perf(qwen4_exp): dynamic batch-aware MTP round_columns=8 cap for host/disk experts`**
   (`src/runtime/engine/qwen4_exp_core.cpp`)
   - Enables `round_columns = 8` (`NINFER_BATCH_ROUND_COLS`, default `8`) for host/disk-expert MTP
     verification, dynamically capping per-stream draft width when `active_batch > 1` so concurrent
     verifications stay inside the `T <= 8` fast decode/narrow-miss kernels (`b=1 → 7 drafts`,
     `b=2 → 3 drafts/stream`, `b=3..4 → 1 draft/stream`).
   - Fixes a pre-existing edge case in `round_drafts()` where `b > round_columns / 2` fell through
     to returning full `widest` drafts instead of `0` (plain batched decode).
   - Delivers **`+32.4%` 2-stream aggregate speedup** (`70.57 → 93.41 tok/s` lossless at 131K,
     `92.62 tok/s` at full 262K) and **`123.28 tok/s`** 4-stream lossless aggregate at 65K with zero
     single-stream regression.
3. **`perf(qwen4_exp): opt-in Q6KProxyHead MTP verify rescore and configurable miss staging`**
   (`src/runtime/engine/qwen4_exp_core.cpp`, `src/models/qwen4_exp/executor.cpp`)
   - Adds `NINFER_Q6K_PROXY_TARGET` (default `0`, preserving G7's `proposal_only_proxy = true`
     default). Setting `=128` enables full-target `Q6KProxyHead` top-128 verify rescoring for greedy
     and narrow `top_k <= 32` requests (leaving wide sampling and logprobs on the full Q6_K head).
   - Adds `NINFER_STAGING_MIB` (clamped `16..256`, default unchanged) so 6 GB host-expert configs
     can trim miss staging from `128 MiB` to `32 MiB` (`+20–28 MiB` net GPU expert cache).
   - Combined (`NINFER_Q6K_PROXY_TARGET=128 NINFER_STAGING_MIB=32`): `+1.41 tok/s` bit-exact
     lossless (`82.35 → 83.76 tok/s`, `13/13` SHA-256 parity with stock).

### Upstream PR Readiness

- **Direct PR candidates for `schlambos/ninfer-beyond-vram` (`exp/qwen4-g7-opt`):** Commits 1 and 2
  are 100% bit-exact lossless, guarded cleanly (`cc == 750` / `NINFER_BATCH_ROUND_COLS`), and
  immediately applicable to Matt's 6 GB RTX 2060 Mobile G7 target. Commit 3 preserves G7's exact
  default policy (`proposal_only_proxy = true`, `128 MiB` staging) while exposing opt-in env controls.
- **Direct PR candidate for upstream `iamwavecut/ninfer-all`:** Commit 2 (`round_columns = 8` for
  host/disk-expert MTP + `round_drafts()` `width <= 1 → 0` fix) benefits every host/disk-expert GPU
  serving `--max-concurrency >= 2`.

---

## Launch Profiles (`scripts/precision-qwen4/run-qwen4.sh`)

[`scripts/precision-qwen4/run-qwen4.sh`](../../scripts/precision-qwen4/run-qwen4.sh) wraps the
promoted defaults and supports one-variable profile switching via `QWEN4_PROFILE`:

| Profile | Concurrency & Context | MoE Routing | Notable Flags | Best For |
|---|---|---|---|---|
| **`fast`** *(default)* | `2` streams @ `262,144` | `--experts-per-token 6 --expert-token-alpha` | `--qsa-indexer-dtype int8 --kv-resident 8192` | Best overall speed + 2-stream 262K (`82.4` 5w mean, `98.7` 2-stream agg, 15/15 eval, `<1.02%` PPL) |
| **`lossless`** | `2` streams @ `262,144` | Full top-8 | `--qsa-indexer-dtype int8 --kv-resident 8192` | Bit-exact parity (`13/13` SHA-256 vs stock); set `QWEN4_MAX_CONCURRENCY=1` for `78.8` 5w mean |
| **`quad`** | `4` streams @ `65,536` | `--experts-per-token 6 --expert-token-alpha` | `--gdn-state-fp16 --qsa-indexer-dtype int8 --kv-resident 8192` | Peak multi-stream throughput (`134.3 tok/s` agg; set `QWEN4_EXPERTS_PER_TOKEN=8` for `123.3 tok/s` lossless) |

All three profiles set:
```bash
NINFER_Q6K_PROXY_TARGET=128
NINFER_STAGING_MIB=32
NINFER_DOWN_STRIP4_T8=1
NINFER_BATCH_ROUND_COLS=8
```

---

## Benchmarks

### 1. Full 5-Workload Single-Stream Shootout (`scripts/g7-qwen4/eval/requests/`, `262K` Context)

Sequential fresh-server runs on the frozen 5 G7 workloads (`51p` → `38,098p`), warm steady state,
4 s thermal cooldown between runs:

| Configuration | Expert Cache | `short_prose_512` (`51p`) | `short_code_384` (`372p`) | `med_2k_384` (`2,027p`) | `med_9k_384` (`10,495p`) | `arch_32k_512` (`38,098p`) | **5-Workload Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `aa1c160c1`** (`conc=1`) | `2,967.9 MiB` | `91.64` | `83.71` | `69.76` | `68.92` | `66.70` | **`76.15` tok/s** |
| **`lossless` (`conc=1`, `idx int8`, `kv 8192`)** | `2,995.9 MiB` | `92.56` | `84.91` | **`77.06`** (+10.5%) | **`74.91`** (+8.7%) | `64.33` | **`78.75` tok/s (+3.4%)** |
| **`lossless` (`conc=2`, `idx int8`, `kv 8192`)** | `2,969.9 MiB` | `89.75` | `82.12` | `74.48` | `72.05` | `61.20` | **`75.92` tok/s** |
| **`topk 7 + alpha` (`conc=2`)** | `2,957.1 MiB` | `86.19` | `90.17` | `76.52` | `73.22` | `64.30` | **`78.08` tok/s (+2.5%)** |
| **Promoted `fast` (`topk 6 + alpha`, `conc=2`)** | `2,944.3 MiB` | `90.62`¹ | **`98.30`** (+17.4%)¹ | **`79.40`** (+13.8%)¹ | **`78.02`** (+13.2%) | `65.68` (`39.8s` TTFT) | **`82.40` tok/s (+8.2%)** |

¹ At `conc=1`, `topk 6 + alpha` (`D07`) reached **`93.62 tok/s`** 3-short-workload mean (`94.92 / 103.23 / 82.72`).

### 2. Tier B Pure-Lossless Kernel Ablation (3 Short Workloads, `conc=1`, `262K`)

Every run below produced the **exact same greedy MTP acceptance counts** (`306/450`, `227/344`,
`208/381`) as stock:

| Run | Change vs Stock | Expert Cache | Mean tok/s | `short_prose_512` | `short_code_384` | `med_2k_384` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `A01` | Stock `aa1c160c1` | `2,967.9 MiB` | `82.35` | `92.38` | `84.33` | `70.33` | Baseline |
| `A02` | `+ PROXY_TARGET=128 + STAGING_MIB=32` | `2,987.9 MiB` | `83.76` (+1.7%) | `93.83` | `85.94` | `71.50` | **Kept (opt-in)** |
| **`A04`** | **`A02 + DOWN_STRIP4_T8=1`** | **`2,987.9 MiB`** | **`84.25` (+2.3%)** | **`94.29`** | **`86.41`** | **`72.05`** | **Kept (default on)** |
| `A03` | `A02 + UP_G32_T8=1` | `2,987.9 MiB` | `83.24` (`-0.52`) | — | — | — | Rejected / removed |
| `A05` | `A02 + Q80_MMA_SM75=1` | `2,987.9 MiB` | `83.35` (`-0.41`) | — | — | — | Rejected / removed |
| `A06` | `A02 + BG_PROMOTE_MTP=1` | `2,987.9 MiB` | `83.16` (`-0.60`) | — | — | — | Rejected / removed |

### 3. Multi-Stream Concurrency (`short_prose_512` + `short_code_384` in Parallel)

| Run | Config | Streams | Expert Cache | Aggregate Decode | Per-Stream Decode | Wall Time |
|---|---|---:|---:|---:|---|---:|
| `M03` | Unpatched `conc=2`, `131K`, `--draft-tokens 7` (lossless) | 2 | `2,969.9 MiB` | `70.57` tok/s | `40.34, 36.04` | `14.07 s` |
| `M04` | `conc=2`, `131K`, `--spec none` (lossless) | 2 | `3,022.5 MiB` | `76.88` tok/s | `43.94, 40.31` | `12.92 s` |
| `M02` | Static `conc=2`, `131K`, `--draft-tokens 3` (lossless) | 2 | `2,771.9 MiB` | `89.99` tok/s | `51.44, 47.24` | `11.34 s` |
| **`D01`** | **Patched `round_columns=8`, `conc=2`, `131K`, `draft-tokens 7` (lossless)** | **2** | **`2,969.9 MiB`** | **`93.41` tok/s (+32.4%)** | **`53.39, 48.15`** | **`10.94 s`** |
| **`D02`** | **Patched `round_columns=8`, `conc=2`, `262K`, `draft-tokens 7` (lossless)** | **2** | **`2,969.9 MiB`** | **`92.62` tok/s** | **`52.94, 47.71`** | **`11.17 s`** |
| **`D08`** | **Promoted `fast` (`conc=2`, `262K`, `topk 6 + alpha`)** | **2** | **`2,944.3 MiB`** | **`98.66` tok/s** | **`56.39, 53.53`** | **`10.52 s`** |
| **`D04`** | **Patched `round_columns=8`, `conc=4`, `65K`, `gdn-fp16` (lossless)** | **4** | **`2,967.6 MiB`** | **`123.28` tok/s** | **`35.23, 32.04 ×2`** | **`16.55 s`** |
| **`D09`** | **Promoted `quad` (`conc=4`, `65K`, `gdn-fp16`, `topk 6 + alpha`)** | **4** | **`2,902.3 MiB`** | **`134.25` tok/s** | **`38.37, 36.06 ×2`** | **`15.28 s`** |

### 4. Quality (`9/9`), Behaviour (`6/6`), SHA-256 Parity, and Perplexity

Quality (`scripts/g7-qwen4/eval/quality.py` + executable test of `median_sorted`) and behaviour
(`behaviour.py`: `preserve_thinking` `None/True/False`, Spanish, Chinese, refusal), plus
`ninfer-perplexity --context 4096 --stride 2048 --kv-dtype int8` on `github_code_24k.txt` (6,813
tokens) and `wiki_en_24k.txt` (5,738 tokens):

| Configuration | Quality | Behaviour | Greedy SHA-256 Match vs Stock | `github_code_24k` PPL (Δ) | `wiki_en_24k` PPL (Δ) |
|---|:---:|:---:|:---:|---:|---:|
| **Stock `aa1c160c1` (`idx fp32`, `topk 8`)** | `9/9` | `6/6` | `13/13` (ref) | `1.952383` (ref) | `7.421752` (ref) |
| **`lossless` (`conc=2`, `262K`, `idx int8`, `kv 8192`)** | **`9/9`** | **`6/6`** | **`13/13` exact** | **`1.950631`** (`-0.09%`) | **`7.404147`** (`-0.24%`) |
| **`lossless` (`conc=4`, `65K`, `gdn-state-fp16`)** | **`9/9`** | **`6/6`** | `10/13` | `1.956911` (`+0.23%`) | `7.378995` (`-0.58%`) |
| **`topk 7 + alpha` (`conc=2`, `262K`)** | **`9/9`** | **`6/6`** | `10/13` | **`1.954208`** (`+0.09%`) | **`7.453651`** (`+0.43%`) |
| **Promoted `fast` (`topk 6 + alpha`, `conc=2`, `262K`)** | **`9/9`** | **`6/6`** | **`12/13` exact** (`7/7` quality) | **`1.967984`** (`+0.80%`) | **`7.497216`** (`+1.02%`) |
| `topk 5 + alpha` *(PPL reference only)* | — | — | — | `1.979297` (`+1.38%`) | `7.579344` (`+2.12%`) |
| `--expert-route-bias 0.02` *(REJECTED)* | **`7/9` FAIL** | `6/6` | `8/13` | — | — |
| `--expert-route-bias 0.03` *(REJECTED)* | **`7/9` FAIL** | `6/6` | `8/13` | — | — |

### 5. Live Production Verification (Anthropic `/v1/messages` + `cache_control`)

Verified live under ProjectTilde's Anthropic Messages harness (`POST /v1/messages` +
`/v1/messages/count_tokens`, explicit `cache_control: {"type": "ephemeral"}` breakpoints, 26 tools)
running the promoted `fast` profile on `127.0.0.1:8097`:

- `126,080`-token prompt (`97.3%` prefix cache hit): TTFT `4.2 s`, **`70.6 tok/s`** decode
- `112,050`-token prompt (`1,236` output tokens, cold prefill): `938.4 tok/s` prefill, **`77.8 tok/s`** decode
- `19,041`-token tool-call turn (`92.8%` prefix cache hit): TTFT `1.7 s`, **`88.5 tok/s`** decode
- `19,512`-token turn (`98.3%` prefix cache hit): TTFT `938 ms`, **`71.3 tok/s`** decode

---

## Rejected Mechanisms & Negative Results

Recorded here so future Turing / 6 GB work does not re-test dead ends:

- **`--expert-route-bias 0.02 / 0.03 / 0.05+`:** Reached `94.9–126.9 tok/s`, **but failed
  `freeze-coding` (`median_sorted` assertion failure) and `tool-loop` arithmetic (`SUM=139` /
  `SUM=135` instead of `195`)** at both `0.02` and `0.03`, and induced severe repetition loops at
  `>=0.05` (and mild looping in multi-stream `0.02`).
- **`--expert-tail-skip 6`:** Induced repetition loops and doubled short TTFT (`0.29 s → 0.55 s`).
- **DFlash2 Q4_0 (`RadixArk/Qwen4-35B-A3B-Dflash2` attached via `attach_dflash2.py --matrix-format q4_0`):**
  Scored `76.1–76.7 tok/s` vs MTP's `84.3 tok/s` because DFlash2's 1024-token materialization
  workspace grew non-loaned workspace (`499 → 867 MiB`), shrinking expert cache (`2,968 → 2,411 MiB`),
  while draft acceptance was only `26–36%` vs MTP's `55–68%`.
- **Upstream `iamwavecut/ninfer-all` alternative quants evaluated:**
  - *OrbitQuant STQ 3-bit (`14.39 GiB`)*: has no CPU expert worker (`docs/models.md`), unsuitable for
    6 GB VRAM where ~74% of routed experts live in host RAM.
  - *QUASAR IQ2_S (`13.93 GiB`)*: mismatched gate/up quant types in 11 layers (disables fused decode,
    `-8–9%`) and Q5_K head (loses `Q6KProxyHead`).
- **Negative Tier A / runtime sweeps:**
  - `--expert-cpu-threads` `8` (`80.61`), `10` (`80.37`), `12` (`65.09` — oversubscribes GPU service
    thread) all lost to physical core count `6`.
  - `--draft-min-p` `0.45` (`66.77`), `0.60` (`73.25`), `--adaptive-mtp` (`72.88`), `--draft-tokens 3`
    single-stream (`80.0`) all lost to `--draft-tokens 7 --draft-min-p 0.8`.
  - `NINFER_MISS_COPY_KERNEL=1` (`77.71`), `--ngram-ram-mib 4096` (`79.94`), `--expert-dma-share 0.0`
    (`62.09`) / `0.5` (`78.85`), and `--kv-dtype rk4v4` / `k8v4` (`-128 MiB` expert cache) all trailed
    defaults.
- **Negative Tier B kernel experiments (ablation above, stripped from code):** `UP_G32_T8`
  (`-0.52 tok/s`), `Q80_MMA_SM75` (`-0.41 tok/s`), `BG_PROMOTE_MTP` (`-0.60 tok/s`).
