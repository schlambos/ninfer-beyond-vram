# T6 tools and integrator runbook (Hy4.1 M5, corrected V3 schema revision 4)

This directory is owned by T6 (`exp/hy41-m5-t6`). Authoritative integration patches and
manifests for the corrected handoff live in **`/mnt/sn850/hy41/evidence-m5-t6/correction-1/`**.

**Never use patches in `/mnt/sn850/hy41/evidence-m5-t6/` root** (`patch-tests-registration.patch`,
`patch-t4-lookahead-bytes.patch`, `patch-t2-graph-wait-stamps.patch`, `branch-t6-*.patch`,
`apply_t2.py`, `apply_t4.py`, `apply_layer_dump.py`, `apply_tests.py`): they are superseded by
`correction-1/`. The legacy root test patch duplicated new-file diffs that already exist on this
branch and only passed multi-argument `git apply --check` (which checks all patch arguments
against the same unmodified tree, not sequential application). The corrected
`correction-1/patches/patch-tests-registration.patch` contains **CMake hunks only**.

## 1. Before switching M4: capture missing baselines on a private M4 listener

The integrator (never a T6 worker) owns starting and stopping private listeners. Do **not**
send serving requests to live M4 on `127.0.0.1:8080`.

Private M4 baseline listener: same environment and arguments as `/mnt/sn850/hy41/serve-hy41-q4.sh`
(read it; do not edit it), except `--host 127.0.0.1 --port 18080` and without `--route-trace`.
For a plain baseline launch the same binary with `--spec none` and `--lookup-ngram 0`
(check `--help` of the private binary on the integrator's side before starting; `--spec none`
and `--lookup-ngram 0` disable speculative drafting while keeping model/artifact/mirror identical).

Code-reviewed server contract (`src/serve/openai_chat_request.cpp`, `openai_common.cpp`,
`include/ninfer/base.h`):
- `logprobs` is boolean; `top_logprobs` integer must be in `[0, 20]` (`kMaximumTokenLogprobs = 20`)
  and `top_logprobs > 0` requires `logprobs == true`.
- `probes.py` sends `logprobs: true, top_logprobs: N` (`N` default 20, `--top-logprobs` range 1..20).
- Streaming logprobs appear on `choice.logprobs.content` (delta fallback also read); each entry
  has `"token"` (string), `"logprob"`, `"top_logprobs"` entries with `"token"`, `"logprob"`, `"bytes"`.
- `/stats` is `ninfer.load` shape with `object == "ninfer.stats"`, `model` string id,
  `uptime_seconds`, `experts` and `counters`. `probes.py` parses `/stats` via `fetch_stats()`.

Commands (tested offline against the fake server in `test_probes.py`; `--help` runs need no server):

```sh
TOOLS=/path/to/integrated/tools/hy4_t6
PRIV=http://127.0.0.1:18080
OUT=/mnt/sn850/hy41/evidence-m5-<UTC>/m4-baselines

python3 "$TOOLS/probes.py" --base "$PRIV" --help
python3 "$TOOLS/probes.py" --base "$PRIV" parity --out "$OUT" --mode plain --top-logprobs 20
# (For drafted baseline, start the private server with M4's exact launcher flags, then:)
python3 "$TOOLS/probes.py" --base "$PRIV" parity --out "$OUT" --mode drafted --top-logprobs 20
python3 "$TOOLS/probes.py" --base "$PRIV" stats --out "$OUT/server-state"
# Interval /stats snapshots around the unchanged scorer interval (M4 reproduces 1,822.600 GB H2D,
# 672.929 GB drive reads, 2,313 tokens, 903 rounds when taken around cb.py full):
python3 "$TOOLS/stats_delta.py" --before B.json --after A.json --init INIT.json \
  --label "M4 cb.py full" --json interval-m4.json
```

`parity` writes into `<out>/<mode>/` (`plain/` and `drafted/` never overwrite each other) and saves
`stats-before.json`, `stats-after.json` and `parity-meta.json` in each mode directory. `--mode`
records the label and metadata only: **server launch flags select plain vs drafted**, not the
HTTP request. If a server connection is refused, `probes.py` exits with code 2 and a single
`PROBE FAILED: cannot reach server at ...` message (no traceback, sockets closed).
`probes.py --base http://127.0.0.1:<free-port> parity --out /tmp/x` on an unlistening port
returns exit code 2 (verified in `test_probes.py`).

### `test_t6_matched_logits.cpp` CLI / environment contract (code-reviewed)

The test binary `ninfer_hy4_flash_t6_matched_logits_test` takes **no command-line flags**
(`int main()` ignores argv) and exits `77` (`SKIP_RETURN_CODE`) when `NINFER_HY4_FLASH_ARTIFACT`
is unset. Do not pass `--help` to it expecting help — it would run a model load if artifact env is
set. Inputs and outputs (all environment variables):

| Variable | Meaning / default |
|---|---|
| `NINFER_HY4_FLASH_ARTIFACT` | required path to `.ninfer` text artifact (skips 77 if unset) |
| `NINFER_HY4_ENGRAM` | optional Engram table path (default `""` unless model Engram enabled, where engram source resolves it) |
| `NINFER_T6_MODE` | `decode` (default, width-1 forwards) or `verify` (windows of width `NINFER_T6_WIDTH`); anything else exits 1 |
| `NINFER_T6_WIDTH` | verify window width (default `4`) |
| `NINFER_T6_STEPS` | positions to capture after the prompt (default `8`) |
| `NINFER_T6_TOKENS` | text file of token ids (space/comma/newline separated): first `NINFER_T6_PROMPT_LEN` are prompt, then forced continuation |
| `NINFER_T6_PROMPT_LEN` | prompt length in token file (default `9`, minimum `2`; default token set has 9 prompt ids) |
| `NINFER_T6_OUT` | output NLG1 dump path (default `t6-<mode>.nlg`) |
| `NINFER_T6_GRAPHS` | `0` disables CUDA graphs; unset or any other value enables them (default on) |

Each NLG1 row stores `request, position, width, column, fed, next, history_hash` and `vocab`
float32 logits. The executor head outputs BF16 (`executor.logits()` shape `{vocab, rows}` with row
stride `ne[0]`): the test copies `vocab` BF16 words of the requested `column` (byte offset
`column * ne[0] * 2`) and widens bit-exactly to float32 (`uint32(u16) << 16`). Earlier drafts read
`vocab * 4` bytes as float32 from a BF16 buffer and ignored `column`; both fixed here.

## 2. Integration order (merge branches; `git apply` integration-only patches one by one)

Follow `HY41-M5/INTEGRATE.md`: create a fresh worktree/branch from pinned M4
`52cb5229a5f628c48b8fe3ef38aaef0524b4da40` (integrator owns all Git state; never touch M4's
worktree or other tracks' worktrees). Use `git merge` (or `git cherry-pick`) for Git branches so
Git performs 3-way merges; do **not** `git apply` whole-branch diffs on top of sibling branches.
Apply integration-only patches **one at a time** with `git apply` and check `git diff --check`.

Exact order (verified with real sequential merges and `git apply` on disposable Mac temp clones;
see `correction-1/README.md` and `correction-1/offline/sequential-verification.txt` for exact
results, including T2's corrected SHA when available or the BLOCKED reason):

1. Merge T1 / T3.2 per their corrected handoffs (`exp/hy41-m5-t1` at its accepted SHA, `exp/hy41-m5-t3`
   at `755a48dad18346070a55378b726563180dd0d033`), then apply T3.2's
   `/mnt/sn850/hy41/evidence-m5-t3/correction-2/integration-only.patch`.
2. Merge accepted T4.3 `exp/hy41-m5-t4` at `c1af3b8bf0916f6d420cf1bad04e64436d2486f8`
   (`git merge --no-ff c1af3b8b...`; verified clean with T3.2). Then apply, in order:
   - `/mnt/sn850/hy41/evidence-m5-t4/correction-3/expert-transport-integration.patch`
     (SHA-256 `dcb500d1a083a46e609a253efd5864ca3c9f0fa45803f3549b89912a8b76f642`)
   - `correction-1/patches/patch-t4-lookahead-bytes.patch`
     (built and verified on T4.3 `c1af3b8b` + that integration patch; never on bare M4).
   - Reconciling with `ExpertDeliveryStats` if T1/T3 changed struct fields: T6's patch adds
     `la_gpu_copied_bytes` and `la_nvme_read_bytes` and updates `operator-`, `operator+` and
     `operator+=`. T1 does not touch those lines in tested layouts; if context shifts, stitch by
     symbol (`operator+` and `operator-` must list both new fields; `operator+=` delegates to
     `operator+`) and re-run `correction-1/test_expert_delivery_stats.cpp`.
3. Merge T2's corrected branch `exp/hy41-m5-t2` at T2's **corrected final SHA** recorded in T2's
   corrected `RESULT-t2.md` (never old `efcbc597`), apply T2's corrected
   `integration-t2-shared-only.patch` from T2's `correction-1/`, and apply T6's T2-facing
   `correction-1/patches/patch-t2-graph-wait-stamps.patch` when present.
   - If `RESULT-t6.md` starts with **BLOCKED** on the T2 binding: T2's corrected final SHA was not
     available when T6 finished. Do **not** apply any T2 stamp patch from old evidence. Either
     integrate without T2's stamp counters (`graph_wait` stays `null` in `/stats` and T2/CUPTI
     trace waits remain truthful — never fake zero) or, once T2's corrected branch SHA is final
     and verified clean, run T6's tested generator
     `python3 correction-1/build_t2_graph_wait_patch.py --base-tree <M4+T4.3+T2final tree> --t2-sha <T2_final_SHA> --out /tmp/patch-t2-graph-wait-stamps.patch`,
     verify it with real `git apply` in a temp copy, apply it, and run
     `test_expert_delivery_stats.cpp` and `correction-1/t2_host_test/` tests against the result.
4. Merge T5 per its corrected handoff if in scope (T6 never touches T5's controller or router).
5. Merge T6 `exp/hy41-m5-t6` at the final SHA in `RESULT-t6.md`.
   - With T3.2's branch + `correction-2` patch already in, `git merge` produced conflicts in exactly
     5 adjacent-insertion hunks of `src/runtime/engine/hy4_flash_core.cpp` (both sides inserted
     lines right before the same `executor.forward*` call): `feed_prompt`,
     `shared_prefill_step` (`forward_pieces` try block), `branch_step` long chunk, `branch_pass`,
     and `decode_step`'s `alone` loop. **Symbol-level resolution: keep both sides.** Keep T3.2's
     `prompt_bracket_activate`/`PromptBracketGuard` lines (and `bracket.leave` updates and
     `instance.executor->forward(r.slot, r.feed, 1, models::hy4_flash::Executor::Phase::Decode)`
     4-argument call and its comment verbatim), and place T6's single `trace_ctl.forward_*` call
     immediately before the `executor` call line outside/beside (never inside) T3.2's bracket
     guard conditions. No other files conflicted in the T3.2+T4.3+T6 merge test.
   - Verify all `executor.forward*`, `executor.decode`, `executor.verify` sites after stitching:
     each has a matching `trace_ctl.forward_*` call before it (grep for `trace_ctl.forward`).
6. Apply integration-only CMake and dump patches (each sequentially, never stacked with old copies):
   - `correction-1/patches/patch-tests-registration.patch` (CMake files only; registers
     `ninfer_route_trace_v3_test`, `ninfer_route_trace_calls_test`,
     `ninfer_hy4_flash_t6_matched_logits_test`, `ninfer_hy4_flash_t6_bf16e4_head_test`).
   - `correction-1/patches/patch-t6-layer-dump.patch` (optional per-layer divergence dump;
     strictly env-gated off by default via `NINFER_HY4_LAYER_DUMP`; verified to apply cleanly
     on merged T3.2+T4.3+T6 and T4.3 trees).
   - `include/ninfer/observability/resources.h`, `src/serve/load_report.cpp` and
     `src/runtime/engine/hy4_flash_core.cpp` counter publication are already on the T6 branch —
     never apply an old root `branch-t6-source.patch` on top of branch merge (that would
     duplicate edits). `graph_wait` in `/stats` is `null` until real device wait stamps are
     harvested; `lookahead.gpu_copied_bytes` and `nvme_read_bytes` are `null` until T6's T4 patch
     adds the fields to `ExpertDeliveryStats`.
7. Commit the combined source with provenance, run host/Python tests on Mac or integrated build
   tree, then run the **single clean integrated sm_86 build** on schllm (integrator stops
   `ninfer-hy41.service` for exclusive build/GPU validation per `INTEGRATE.md`).

## 3. Host tests, Python suites, then GPU parity / exactness tests

Host/CPU and Python checks (on Mac pre-integration and on schllm integrated build; set
`PYTHONWARNINGS=error::ResourceWarning` for clean socket/file hygiene):

```sh
# CTest host targets in integrated build:
ctest --test-dir "$BUILD" --output-on-failure \
  -R '^(ninfer_route_trace_v3_test|ninfer_route_trace_calls_test|ninfer_load_report_test)$'

# Cross-language C++ producer -> Python strict reader check (run after building both targets):
mkdir -p "$EV/cross" && "$BUILD/tests/ninfer_route_trace_calls_test" "$EV/cross"
# Merge writer captures if desired, or run test_routetrace.py with T6_CPP_CAPTURE_DIR=$EV/cross:
T6_CPP_CAPTURE_DIR="$EV/cross" python3 "$TOOLS/test_routetrace.py"
PYTHONWARNINGS=error::ResourceWarning python3 "$TOOLS/test_logit_compare.py"
PYTHONWARNINGS=error::ResourceWarning python3 "$TOOLS/test_first_divergence.py"
PYTHONWARNINGS=error::ResourceWarning python3 "$TOOLS/test_probes.py"
T6_M4_STATS_DIR=/mnt/sn850/hy41/evidence-m4-20261226T153823Z/champion \
T6_LOAD_REPORT_JSON_DIR=<dir from running test_load_report with an output dir arg> \
  PYTHONWARNINGS=error::ResourceWarning python3 "$TOOLS/test_stats_delta.py"
```

Note `ninfer_route_trace_calls_test` (and `ninfer_route_trace_v3_test`) write files; give
`ninfer_route_trace_calls_test` a fresh empty output directory argument. In CMake it links
`ninfer_core`'s `RouteTrace` (CUPTI-enabled on schllm); tests set `Schema.activity=false` and an
explicit deterministic clock hook for reproducible timestamps, and pass `T6_CPP_CAPTURE_DIR` to
`test_routetrace.py` to validate every produced capture against `expected.json`.

GPU tests (private, after service stopped or exclusive GPU window; one process at a time):

```sh
BUILD=/mnt/sn850/hy41/m5/build
ART=/mnt/sn850/hy41/hy4.1-flash-q4_k_m-text.ninfer
ENG=/mnt/sn850/hy41/hy4.1-flash-engram-iq4_nl.ninfer

# Head weight identity vs GEMV/GEMM arithmetic separation:
NINFER_HY4_FLASH_ARTIFACT="$ART" NINFER_HY4_ENGRAM="$ENG" \
  "$BUILD/tests/models/hy4_flash/ninfer_hy4_flash_t6_bf16e4_head_test"
# Expected: exit 0 and "0 of N unpacked weights differ" (nonzero weight diffs FAIL). GEMV/GEMM
# differences vs raw-head cuBLAS are reported, never failed.

# Matched-history logits: decode (width 1) vs verify (width w) on identical forced tokens/history,
# graph vs eager, widths 2, 4, 8. Graph vs eager at identical width uses STRICT logit_compare
# (no --allow-width-diff); decode vs verify compares width-1 col 0 with width-w col j via
# --allow-width-diff (still requires identical position, history hash and fed/next tokens).
mkdir -p "$EV/logits"
for g in 1 0; do
  NINFER_HY4_FLASH_ARTIFACT="$ART" NINFER_HY4_ENGRAM="$ENG" NINFER_T6_GRAPHS=$g \
    NINFER_T6_MODE=decode NINFER_T6_OUT="$EV/logits/dec-g$g.nlg" \
    "$BUILD/tests/models/hy4_flash/ninfer_hy4_flash_t6_matched_logits_test"
  for w in 2 4 8; do
    NINFER_HY4_FLASH_ARTIFACT="$ART" NINFER_HY4_ENGRAM="$ENG" NINFER_T6_GRAPHS=$g \
      NINFER_T6_MODE=verify NINFER_T6_WIDTH=$w NINFER_T6_OUT="$EV/logits/ver-w${w}-g$g.nlg" \
      "$BUILD/tests/models/hy4_flash/ninfer_hy4_flash_t6_matched_logits_test"
  done
done
for w in 2 4 8; do
  python3 "$TOOLS/logit_compare.py" full "$EV/logits/ver-w${w}-g1.nlg" "$EV/logits/ver-w${w}-g0.nlg" \
    --json "$EV/logits/graph-vs-eager-w${w}.json" || true   # exit 2 means measured bit diff (report!)
  for g in 1 0; do
    python3 "$TOOLS/logit_compare.py" full "$EV/logits/dec-g$g.nlg" "$EV/logits/ver-w${w}-g$g.nlg" \
      --allow-width-diff --json "$EV/logits/dec-vs-ver-w${w}-g$g.json" || true
  done
done
```

Expected: comparisons either show bit-identical rows (`exact: true`, exit 0) or name the first
differing position, both top-two margins, max |dlogit| and KL (exit 2 — a measured finding, never
a crash and never a loosened threshold; `|| true` above only lets all pairs run so every report is
written). `logit_compare.py full` default still refuses mismatched widths (exit 1) unless
`--allow-width-diff` is passed.

## 4. Traced private validation run (decode + >2K multi-chunk prefill + branch/retrieval + cancel)

On an integrator-owned private listener (`127.0.0.1:18080`, `--max-concurrency 1`), start with
M4's flags plus `--route-trace /mnt/sn850/hy41/evidence-m5-<UTC>/traces/run1.bin` (path must not
exist; recorder uses `"wbx"` exclusive create and rejects second trace per process). Also set
`NINFER_ROUTE_TRACE_ACTIVITY=1` (default) so CUPTI kernel/memcpy activity is recorded.

Exercise on that private listener:
1. Plain decode + DFly drafted rounds (force `--lookup-ngram 8` and default DFly via env) and
   short prompts (< 256 tokens, 9..256 mini-bank path, >256 prefill_sweep path).
2. A **non-final multi-chunk prefill prompt > 2,048 tokens** (e.g. 3,200-5,000 tokens producing
   non-final chunks and final prompt tail; test with mini-bank default `NINFER_HY4_MINI_BANK=64`
   and with `NINFER_HY4_MINI_BANK=0` to cover both sweep-plan and `serve()` paths).
3. Retrieval / branch / prefix-reuse multi-turn case (shared prefix >1,024 tokens then follow-up;
   `branch_step` / `branch_pass` runs where branches exist) and a cancellation mid-stream followed
   immediately by a short recovery request.

Check the binary trace with the strict reader:

```sh
python3 "$TOOLS/routetrace.py" check TRACE.bin                 # must print ACCEPTED, exit 0
python3 "$TOOLS/routetrace.py" summary TRACE.bin --json summary.json
python3 "$TOOLS/routetrace.py" timing TRACE.bin --json timing.json
```

Expected invariants for corrected V3 rev 4 correlation model:
- Footer `Complete`, zero `cupti_dropped`, contiguous `seq == index`, valid CRC on all records,
  `kVersion == 4` (v3 draft captures are rejected with `unsupported version`).
- `StepBegin.phase == StepEnd.phase` for every step (never `unknown`); `StepBegin.rows == StepEnd.rows`.
- Every `Call` has a known `step`, capture-unique `call_id`, and for non-sweep calls `sequence`
  forming exact `[base_sequence+1 .. base_sequence+n]` for that step with no missing delivery
  sequences. Every route row joins by `call_id`, has `top_k` (16) distinct ids in `0..511` and
  `row` in `0..T-1`, and `rows*16 == call.pairs`. Passes over `layers` have layer order `0..layers-1`.
- `decode`, `verify`, `control` steps have exactly 1 pass and body `pairs == width * top_k`;
  `prefill`, `prompt_tail`, `branch` have `>= 1` passes (multi-pass branch/shared-prefill steps
  included); `deferred`/`idle` have zero Call records; `warmup` may have 0 or more valid passes.
- Graph-wait measurement:
  - In `timing()`: `wait_kernel_ns` is readiness + wave wait kernels (`wait_phase`,
    `wait_ready_phase`, `wait_published*`, `wait_wave*`) and NEVER includes `retire_request` or
    `retire_wave*` (those appear separately in `retire_wait_ns`). `gpu_busy_ns` is non-wait GPU
    union; `gpu_idle_ns` is whole-GPU idle inside `measurement_window_ns` (NOT host enqueue gap).
  - Under graph replay on a driver where CUPTI reports graph kernels (`graph_activity_records > 0`),
    `ready_wait_ns` / `wave_wait_ns` intervals are nonzero or explicitly `already ready` (~us kernel
    occupancy). If CUPTI omits graph kernels on this driver, `graph_wait_observed` may be `False`
    with `graph_wait_note` explaining it — never silently accept substituted zeros. Check both
    `timing().graph_activity_records` and `/stats` `graph_wait` (`device_ns`, `samples`, `lost`):
    when T2 stamps patch applied, `graph_wait` is non-null once `samples + lost > 0`, `lost` should
    be `0` (report if nonzero) and `/stats` `graph_wait` never reports eager host waits as device
    waits (`bank_wait_ns` remains the eager host wait).

## 5. Scored suites run with tracing and layer dumps OFF

Run all scored benchmarks (unchanged `cb.py`, `tasks.py`, graders and budgets) with
`--route-trace` absent and `NINFER_HY4_LAYER_DUMP` and `NINFER_T4_TRANSPORT_LOG` unset.
Write-through V3 tracing holds a mutex on every record (`fwrite` to disk on worker and engine
threads), flushes at every step close, emits `Clock` calibration brackets every ~1 s and at start/
finish, and runs a per-step `wait_for_stream` catch-up barrier at `StepEnd`. That is deliberate for
diagnostic completeness and perturbs timing and overlap: traces prove routing identity and
interval structure, never scored throughput. Trace overhead expectation: decode steps add one
stream sync already mostly present via `sample()` plus tens of microseconds of `fwrite`/`fflush`;
sweep prefill adds one `Call` per plan and per chunk plus 16 IDs per routed row (tens to hundreds of
MB for long prompts, bounded by the 1 GiB byte cap which marks `Overflow` and refuses to call
itself Complete). Run one short matched instrumentation-on vs instrumentation-off overhead check
on a private listener (a few rounds on one prompt, not a benchmark suite, never per-commit A/B).
