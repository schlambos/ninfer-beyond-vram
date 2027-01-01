# InfiX-V1-preview on Colab — Operator Summary

## 1. What was built

- New NInfer model family `src/models/infix_v1/` (config, model loader, executor, CUDA kernels) implementing the InfiX-V1-preview architecture from the HF release `InfiX-ai/InfiX-V1-preview` revision `f6914710a20bd8da433d60efad49eff5e97efff1` (MIT):
  - 42 decoder layers: layer 0 dense SwiGLU (width 15488); 41 MoE layers with 288 routed MXFP4 experts (block 32, E2M1 + E8M0), top-13 by sigmoid score with an FP32 router gate and FP32 router bias (selection only), normalized top-k probabilities scaled by 2.0, plus one BF16 shared expert; SwiGLU limits 16 (gate max 16, up ±16).
  - Hybrid attention: 12 full-attention layers (64 Q / 4 KV heads, QK head dim 128, V dim 128, RoPE theta 1e7, partial rotary 0.5) and 30 sliding-window layers (80 Q / 8 KV heads, QK head dim 192, V dim 128, RoPE theta 5e4, partial rotary 0.334 → rotary width 64), sliding window 512, per-head QK RMSNorm, FP32 partial NeoX RoPE, learned per-head attention sink logits in the softmax.
  - BF16 weights/residuals and activations, FP32 norms/sinks/router/router bias; artifact stores BF16 matrices, FP32 vectors and GGUF-MXFP4 expert rows without requantisation (296 BF16, 293 FP32, 82 gguf_mxfp4 objects).
  - Beyond-VRAM expert delivery through the existing `ExpertDelivery` subsystem: device / pinned host / disk tiers, whole-layer banks, persistent expert cache, pointer-table routing and expert cache stats.
- Converter `tools/convert/infix_v1.py` and `infix_v1` recipe; streaming wrapper `scripts/colab/infix_v1_convert_streaming.py` deletes source shards as consumed so the 121.28 GB checkpoint converts on a 236 GB Colab disk.
- Standalone engine runner `apps/infix-cli` (`ninfer-infix`) built from the same NInfer artifact/core libraries; supports greedy/sampled generation, logits dumps, token dumps, timings, memory and expert-delivery stats; `--experts device|host|disk`, `--host-embedding`, cache/bank sizing.
- Colab scripts: `scripts/colab/infix_v1_synthetic.py`, `infix_v1_ref_tiny.py`, `infix_v1_ref_streaming.py` (layer-streamed real reference using the release's `modeling_infix_v1.py` eager path), `infix_v1_driver.py` (tokenizer/chat-template driver), `infix_v1_compare_logits.py`.
- Evidence in `infix-evidence/` on the `infix-v1` GitHub branch and in `/Users/matt/Repos/ninfer/infix-evidence`.

## 2. Reuse inventory and dispositions (donors inspected)

| Donor (commit/branch, files) | Disposition | What changed / why |
|---|---|---|
| `InfiX-ai/InfiX-V1-preview` @ `f6914710a20bd8da433d60efad49eff5e97efff1`: `config.json`, `configuration_infix_v1.py`, `modeling_infix_v1.py`, `tokenizer_config.json` chat template, `README.md`, weight headers, `dflash/config.json`, `InfiX_V1_Tech_Report.pdf` | Reference ported | Architecture math and names reproduced in `src/models/infix_v1` and `tools/convert/infix_v1.py`; MIT licence/attribution retained; no weights requantized. |
| `sgl-project/sglang` `python/sglang/srt/models/dflash.py` (`CandidateSelector`, `DFlashGroupedConv`, `DFlash2DraftModel`, `DFlashAttention`, attention sink bias) and local `src/models/dflash2/{config,drafter}.{h,cpp}`, `src/models/dflash/*`, `src/runtime/contract/{draft_round,draft_policy,series_draft,lookup_draft}.h` at `854fc8542` | Inventoried; **not wired** | Read to understand the bundled DFlash2 (5 layers, block 8, taps [1,10,20,30,39]); no InfiX DFlash2 conversion, execution or acceptance measurement implemented. |
| NInfer fleet-combined reference tree `/Users/matt/Repos/ninfer-fleet-combined` commit `854fc8542` (`exp/fleet-combined-build-test-20261229`): `src/models/flint/{config,model,kernels,executor}.{h,cpp,cu}`, `src/runtime/engine/flint_core.*`, `src/core/expert_delivery.{h,cu}`, `src/models/expert_banks.{h,cpp}`, `src/models/expert_pinning.cpp`, `src/artifact/{binder,materializer,reader,views,formats,schema}.*`, `src/core/{device,arena,weight_view,qtype,tensor,dtype}.*` | Reused/adapted | Family structure and artifact binding pattern adapted from Flint; `ExpertDelivery` reused directly as the delivery/cache/bank subsystem; `StoredExpertBanks`/`stored_expert_blob` logic specialized into `model.cpp` for the one gate_up bank (runner links core/artifact without the monolithic model-loading library). Artifact writer/reader/Binder/MaterializedArtifact reused unchanged. |
| `tools/convert/{pipeline,recipe,methods,model,sources/safetensors,sources/logical,gguf_blocks,flint,mistral5,resources}.py` | Reused/adapted | Conversion framework reused directly; `pack_mxfp4` adapted from `mistral5.py` for the HF adjacent-lane MXFP4 layout → ggml lane order; `dequantize_mxfp4` reused. Fixed stale `_stacked` import in `hy4_flash.py` so the CLI registry imports. |
| `src/models/qwen4_exp/*` and `src/runtime/engine/qwen4_exp_core.{h,cpp}` at `854fc8542` | Inventoried; not adopted for InfiX | Its model-family/executor, expert-demand/cache/prefetch, n-gram drafting and DFlash2 wiring are the existing Qwen4 NBV path. InfiX family structure was adapted from Flint instead and `ExpertDelivery` common core reused; qwen4_exp's SequenceCore-driven scheduling, prefetch, n-gram and drafter wiring are not wired into the standalone InfiX runner (remaining integration work). |
| `src/core/{host_kv_arena,disk_kv_store,paged_kv_cache,evictable_kv_pool,sealed_kv}.{h,cpp}` and `src/core/host_expert_cache.{h,cpp}` at `854fc8542` | Rejected for this sprint's runner | Existing elastic host/disk KV and host expert cache are part of the full engine; the standalone InfiX runner uses a single-sequence device KV cache sized by `--max-context` (tested at 128) and disk/host expert streaming through `ExpertDelivery`. Wiring these for long-context InfiX is remaining schllm/engine work. |
| Upstream `iamwavecut/ninfer-all` preserved branch `05a003896` (`preserved/upstream-master-05a003896`) | Inventoried | The reference tree is a merge descendant; direct upstream-level reassessment not performed; mechanisms in use were taken from the combined commit above. |
| AW2 / G7 / AW1 local branches and `exp/agnes31-aw2` `3c1fc4c0fd8993e98d000042fef5b5984301a044` | Inventoried at ref level | The named AW2 commit is not present in the fetched local clone; banked/size-class delivery is whatever `ExpertDelivery`/`ExpertTier` provides at `854fc8542` (reused via its API). |
| `thehun927/cascade-sm86` | Inventoried at repo level | Separate bespoke sm86 engine for Cascade-3-30B-A3B; no code ported. |
| Local Alienware branches (`aw1/aw2` remotes) | Inventoried at branch level | No code ported; mechanisms are covered by the combined tree. |

## 3. What ran on Colab, and what could not

- **Colab Ampere (A100, sm_80) could not be allocated.** Every attempt (`colab new --gpu A100`, with and without `--high-mem` and `--public-api`) over more than an hour returned HTTP 503 capacity refused; L4 also returned 503. T4 allocated and was used for all execution evidence. **No Ampere numbers exist.** All measured Colab numbers below are T4 (sm_75) numbers, labelled as Colab T4 development evidence; they are not schllm numbers and not Ampere numbers. T4 has 15,360 MiB VRAM (15.0 GiB), 2 vCPU, 12 GiB RAM, 236 GB disk.
- **Runs completed on Colab T4:**
  - Full 121.28 GB checkpoint downloaded (124 model shards + metadata) with parallel curl (~28 min at ~67–75 MB/s).
  - Full conversion to NInfer artifact: 2095.65 s (34.9 min) on 2 vCPU; 675 objects; output 121,283,185,408 bytes; artifact ID `47b58eac78694e10b3c4c35111497650`; payload 121,283,062,528 bytes; formats bf16 296, fp32 293, gguf_mxfp4 82.
  - Full reference forward on real weights: all 42 layers layer-streamed on T4 using the release's own `modeling_infix_v1.py` eager attention/norm/dense/shared-MLP code and per-expert FP32 dequantized MXFP4 `F.linear` MoE math (5.5 min).
  - Full engine run on real weights with T4 VRAM constraints satisfied by `--experts disk --expert-cache-mib 0 --host-embedding` (non-expert device weights 11,685,280,000 bytes; 1 whole-layer bank 2,647,131,136 bytes; 108,532,334,592 expert bytes in the artifact file; host embedding in RAM): logits-only run and 4-token generation run both completed.
  - Tiny synthetic model (2 layers, dense full + MoE SWA) conversion, device/host/disk expert runs and reference comparison completed.
- **Not run:** Ampere A100 build/run; full engine `ninfer-serve`/SequenceCore/frontend integration; DFlash2 drafter execution/acceptance; long-context (262K) or multi-request/concurrent runs; CUDA graphs; MTP (model has none).

## 4. Correctness comparison evidence (measured)

- Tiny synthetic InfiX model (real tokenizer, 2 layers, MXFP4 experts), prompt ids `0,100,200,300,400,500`:
  - Engine device/host/disk expert paths produced identical greedy token sequences `[42114, 32219, 83719, 123943]`.
  - Against the release's HF eager reference: max abs logit diff `0.0009765625` (1 BF16 ulp), mean `4.66e-5`, same argmax/top-1; top-10 set identical, two near-tied ranks swapped.
- Full real InfiX-V1-preview, prompt ids `3085 344 270 6102 294 8760 33 9361 418 834 2004 16` ("What is the capital of France? Answer with one word.", raw tokenizer encode, 12 tokens):
  - Reference: `/content/ref_full_logits.bin` (also in `infix-evidence/ref_full_logits.bin`), top-10 tokens `[128822, 128821, 455, 539, 223, 11111, 9361, 10177, 3011, 8516]`.
  - Engine: `/content/engine_full_logits.bin` (also `infix-evidence/engine_full_logits.bin`), metrics in `infix-evidence/full_compare.json`:
    - argmax agree: `true` (both `128822`, `</think>`)
    - top-20 overlap: `20/20` (same set; order differs among close ranks below the top ~9)
    - max abs diff: `0.765625`; mean abs diff: `0.130585`; RMS diff: `0.165796`; max softmax prob diff: `0.002670`
  - Cause of non-bit-exactness: BF16 rounding/accumulation order (reference casts each expert contribution to BF16 and accumulates in BF16; engine accumulates weighted expert outputs in FP32 fixed/atomic sum then rounds once; attention scores/softmax rounding and norm reduction order also differ), measured rather than hidden. Top-1/top-20 agreement confirms routing, MXFP4 dequantization, dense/shared/routed experts, attention geometry, RoPE and sinks are correct.
- Raw-prompt greedy generation on the full model (`--max-new 4`, greedy, 12-token prompt): tokens `[128821, 2581, 1309, 3287]` decode to `<think>We need answer`. (Raw prompt had no chat template, so top tokens were the special think markers.)
- Thinking / non-thinking / tool calling: the release's chat template renders non-thinking and thinking prompts through the Python driver (raw token ids passed to the engine) and the engine generated real tokens from the full model for both:
  - chat-nothink ("Give a one-sentence summary of sliding-window attention.", 16 prompt tokens): prefill 216.193 s (0.0740 tok/s), 1 decode step 28.818 s (0.0347 tok/s), generated tokens `[15475, 6965]` decoding as `Sliding`; wall 245.013 s, expert read 42,326,507,520 bytes, misses 4605/hits 0.
  - chat-think ("How many r's are in strawberry?", 12 prompt tokens, template opens `<think>`): prefill 180.448 s (0.0665 tok/s), 1 decode step 28.094 s (0.0356 tok/s), generated tokens `[2581, 1309]` decoding as `We need` (start of reasoning); wall 208.543 s, expert read 35,699,490,816 bytes, misses 3884/hits 0.
  - tool calling: the official chat template rendered the tool-declaration + DSML tool-call prompt correctly (285 prompt tokens in thinking mode) with the driver, and `chat_template.jinja` is stored in the artifact resources; model tool-call generation was not run on the slow T4 disk path and the engine runner has no DSML tool-call parser, so end-to-end tool-call parsing/validation is not demonstrated (remaining work for `ninfer-serve` frontend integration).

## 5. Measured Colab T4 numbers (NOT Ampere, NOT schllm)

- Artifact conversion: 2095.65 s (34.9 min), 121,283,185,408 bytes output, 2 vCPU T4 VM.
- Full engine load (disk experts, host embedding, 256 MiB expert keep-free): 43.10 s (logits run), 50.76 s (generation run), including materialization of 11.685 GB device weights and reading 1.06 GB host embedding; 1 layer bank of 2,647,131,136 bytes; 0 persistent cache slots (`--expert-cache-mib 0`).
- Logits-only run, 12 prompt tokens: prefill 153.696 s (0.0781 tok/s); expert requests 41, routes 3301, pairs 6396, misses 3301, hits 0, read/copied 30,340,890,624 bytes (~30.3 GB).
- Generation run (`--max-new 4`, greedy), prefill 12 tokens + 3 decode steps:
  - prefill: 144.774 s (0.0829 tok/s)
  - decode: 3 steps, 68.8235 s total (0.0436 tok/s)
  - wall: 213.602 s
  - expert requests 164, routes 4899, pair requests 7995, pair hits 100, misses 4799, read/copied 44,109,643,776 bytes (~44.1 GB), admissions 0, evictions 0.
  - These runs shared the VM disk with a concurrent 121 GB Drive upload and SHA-256 read for much of the time; numbers are dominated by disk expert streaming (108.5 GB expert tier) and on T4 are development evidence only.
- Drafter acceptance: **not measured** — bundled DFlash2 is not wired into the engine in this sprint.
- Colab CCU: starting reading 2200.00 compute units (rate 1.32/hr for T4); final reading recorded in section 8.

## 6. Artifact and source identities, where preserved

- GitHub: branch `infix-v1` of `schlambos/ninfer-beyond-vram` (cloned working copy `/Users/matt/Repos/ninfer-infix`), built on `854fc8542` of the fleet-combined reference tree; latest commit contains source, converter, scripts and `infix-evidence/` (comparison JSON, reference/engine logits, conversion report, logs).
- Binary: `/Users/matt/Repos/ninfer/infix-bin/ninfer-infix` (2,317,968 bytes; rebuilt with host-embedding option) and matching built binary on the Colab T4 VM.
- Artifact:
  - Local on Colab T4 session `infix-dev`: `/content/infix-v1-preview.ninfer`, 121,283,185,408 bytes, artifact ID `47b58eac78694e10b3c4c35111497650`, SHA-256 `32f05b908b64c38ab470a8a0e27fdeddc41181c2ed29aec4d6b158217b6be8c4`.
  - Google Drive (mounted at `/content/drive`, folder `MyDrive/NInfer-Research-Lab/models/infix-v1/`): `infix-v1-preview.ninfer` (copy completed: `COPY_RC=0`, `SYNC_DONE`, size 121,283,185,408 bytes; Drive read-back SHA-256 `32f05b908b64c38ab470a8a0e27fdeddc41181c2ed29aec4d6b158217b6be8c4`, matching the local artifact), `infix-v1-preview.ninfer.conversion.json`, comparison JSON, logits, logs, scripts.
- Evidence and report: `/Users/matt/Repos/ninfer/infix-evidence/` on the Mac (including `REPORT.md`), `infix-evidence/` on the GitHub branch `infix-v1`, and mirrored in the Drive folder `MyDrive/NInfer-Research-Lab/models/infix-v1/` (`evidence/` plus `REPORT.md`). The branch also carries `src/models/infix_v1/LICENSE-InfiX-V1` and `NOTICE` preserving the InfiX MIT licence and attribution.
- Converter: `tools/convert/infix_v1.py` (recipe `infix_v1`), streaming driver `scripts/colab/infix_v1_convert_streaming.py`.

## 7. What schllm deployment will need when Matt authorizes it (not performed)

- Disk: ~124 GB for the direct HuggingFace download on schllm (121.28 GB weights + metadata/tokenizer) and ~121.3 GB for the built artifact (~246 GB plus scratch if converting locally). Per the owner's 2027-01-01 mandate, model weights/artifacts come from HuggingFace (the original published source) directly on the target host — never relayed between fleet devices or via the Mac; conversion on schllm uses `tools/convert/infix_v1.py` (34.9 min on 2 vCPU Colab is an estimate basis, not a schllm measurement). The Drive copy is preserved backup/evidence.
- Build: Linux `sm_86` (RTX 3090) build of NInfer with the `infix_v1` family; the Colab binary is `sm_75;80` only and is not a schllm deployment artifact. Source is on branch `infix-v1`; the Mac working copy is for code only, not a weight source.
- Memory layout on RTX 3090 (24,576 MiB): non-expert BF16 weights 12.74 GB (11.87 GiB) on device; 1–2 whole-layer expert banks at 2.47 GiB each (one fits alongside ~8–9 GiB expert cache; two banks need careful cache sizing); 108.53 GB routed experts should be host/disk resident (host RAM is the binding constraint on schllm: FLEET-HARDWARE.md records 30.2 GiB, the commissioning prompt notes 47,044 MiB after a swap — validate on schllm); PCIe Gen4 x16; dual NVMe measured ~11.12 GB/s ceiling but expert reads are RAM-limited per FLEET-HARDWARE. Optional host embedding saves 1.06 GB VRAM.
- schllm-side work identified: integrate `infix_v1` into the main engine registry/`SequenceCore`/frontend (chat template dialects, thinking/non-thinking tool call parsing) instead of the standalone `ninfer-infix` runner; wire the bundled DFlash2 drafter and any desired speculative verify; build and benchmark on sm_86; verify artifact SHA-256 and Drive restore; validate long-context SWA/full KV behavior.
- No writes, builds, downloads, service changes or GPU work were performed on schllm or any fleet host.

## 8. Remaining limitations and consumption

- Colab Ampere A100 unavailable throughout (HTTP 503); all evidence is T4. If Ampere numbers are required, a later A100 allocation is needed.
- Full-engine integration (`ninfer-serve`, shared frontend, tool-call parser, OpenAI API) is not wired; InfiX runs via the dedicated `ninfer-infix` family runner and Python tokenizer/chat-template driver.
- Bundled DFlash2 drafter not wired; no acceptance measurement; DFlash2 weights not converted into the artifact.
- Single-sequence only; no concurrency, no CUDA graphs, no CPU expert share; KV cache tested only with max_context 128 (native 262,144 untested); quantized KV formats untested.
- Expert cache was deliberately disabled (`--expert-cache-mib 0`) to fit T4 VRAM; cache hit/miss behavior of a larger device cache was not measured. No knob tuning was performed.
- Colab consumption: starting reading 2200.00 compute units; final reading after stopping the T4 session `infix-dev` was 2195.97 compute units (usage rate 0.00/hr, active assignments 0), so 4.03 compute units were consumed during this commission (failed A100/L4 allocation attempts consumed 0). The Drive copy of this report was written just before shutdown with the then-current reading of 2196.30; this repository/Mac copy records the final post-shutdown reading.
