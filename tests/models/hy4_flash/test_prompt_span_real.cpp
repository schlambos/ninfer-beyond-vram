// Hy4-Flash: prompt spans on a real artifact, with the options the served model runs (skipped
// without an artifact). Ported from iamwavecut/ninfer-all PR #1425's
// tests/models/hy4_flash/test_prompt_span_real.cpp (429f9dac3, Apache-2.0), extended for
// Milestone 5 track T1 and corrected in T1.1. NEEDS A DEVICE, THE ARTIFACT AND THE M4 SERVICE
// STOPPED: it was not run by its author.
//
// A call of more than prefill_chunk tokens takes the layer-major sweep (forward_wide), cut into
// pieces by core/prompt_span_budget.h; the chunk path (calls of at most prefill_chunk tokens)
// is the reference. For every case the two must leave the same position and the same next decode
// step bit for bit (that step reads every row's keys, values and states), and, for a single logit
// row, the same logit row bit for bit. Several rows come from head calls whose width differs
// between the two routes, and a call's route follows its width (tests/models/shared_prompt_check.h),
// so for them the test asserts the same argmax per row and prints the largest difference instead
// of claiming a bit equality the head kernels do not promise. M4's evidence agrees at the level of
// perplexity: champion/ppl/p594-tc0 and p594-sweep-tc0 are equal to every digit.
//
//   NINFER_HY4_FLASH_ARTIFACT  the .ninfer (required)
//   NINFER_SPAN_NGRAM_TABLE    the Engram table .ninfer, when the artifact does not carry it
//                              (the served model: hy4.1-flash-engram-iq4_nl.ninfer)
//   NINFER_SPAN_EXPERTS        disk (default, as served) or host
//   NINFER_SPAN_MIRROR         --expert-mirror directory (disk experts)
//   NINFER_SPAN_PROFILE        --expert-profile file
//   NINFER_SPAN_DFLY_MODEL     the DFly2.1 drafter .gguf (loaded, as served, when set)
//   NINFER_SPAN_MAX_CONTEXT    executor max_context (default 40960; the served value is 131072)
//   NINFER_SPAN_CHUNK          prefill_chunk (default 256, as served)
//   NINFER_SPAN_HOLD_MIB       device memory held before the model loads, so the cache starts
//                              small and spans must split or fall to chunks
//   NINFER_SPAN_NEAR_LIMIT     0 to skip the cases that fill the context to its end (default on)
//   NINFER_SPAN_ONLY           a case name prefix to run alone, e.g. "n10241"
//
// Also export what the service exports (serve-hy41-q4.sh): NINFER_HY4_MINI_BANK=64,
// NINFER_HY4_SWEEP_MAX=10240, NINFER_HOST_TIER_MIB, NINFER_HOST_TIER_POLICY=s3fifo,
// NINFER_HOST_EXCLUSIVE=1, NINFER_HOST_DEMOTE=1, NINFER_ROUNDS_RAM_ONLY=1, NINFER_WIDE_MIN_PAIRS=1024,
// NINFER_HY4_NO_BATCH_GATE=1 and the NINFER_LA_* lookahead settings. The test sets none of them.
#include "../prompt_span_check.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/expert_profile.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = ninfer::models::hy4_flash;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::stoull(value) : fallback;
}

std::string env_str(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? value : "";
}

std::vector<float> bf16_rows(const Tensor& logits, std::size_t rows, cudaStream_t stream) {
    const std::size_t vocab = std::size_t(logits.ne[0]);
    std::vector<__nv_bfloat16> raw(vocab * rows);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(raw.data(), logits.data, raw.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { out[i] = __bfloat162float(raw[i]); }
    return out;
}

struct Outcome {
    std::vector<float> rows;    // the call's last `rows` logit rows, row-major
    std::vector<float> decoded; // the decode step after it
    std::uint32_t position = 0;
    std::uint64_t copied   = 0; // expert bytes the prompt copied to the device
};

struct Ledger {
    std::uint64_t cache_bytes = 0, bank_bytes = 0, free_bytes = 0;
    std::uint32_t cache_slots = 0;
};

Ledger ledger(hy4::Executor& executor) {
    const auto memory = executor.memory().experts;
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return {memory.cache_bytes, memory.bank_bytes, free, memory.cache_slots};
}

class Rig {
public:
    Rig(hy4::Executor& executor, std::uint32_t chunk) : executor_(executor), chunk_(chunk) {}

    // The past, then the tested prompt. `span` feeds it the way the engine does
    // (hy4_flash_core's feed_prompt: calls of up to prompt_step, the last carrying the logit rows,
    // which forward() leaves in rows 0..rows-1); otherwise it runs in calls of one chunk, the
    // chunk-path reference.
    Outcome run(std::span<const std::int32_t> before, std::span<const std::int32_t> prompt,
                std::uint32_t rows, bool span, std::int32_t next) {
        executor_.reset(0);
        const std::uint32_t step = executor_.prompt_step();
        // The past is the same chunk-path calls in both modes, so only the tested prompt differs.
        for (std::size_t at = 0; at < before.size(); at += chunk_) {
            executor_.forward(0, before.subspan(at, std::min<std::size_t>(chunk_, before.size() - at)), 0);
        }
        Outcome out;
        const std::uint64_t copied = executor_.expert_stats().copied_bytes;
        if (span) {
            for (std::size_t at = 0; at < prompt.size();) {
                const std::size_t n = std::min<std::size_t>(step, prompt.size() - at);
                const bool last     = at + n == prompt.size();
                const std::uint32_t r = last ? rows : 0U;
                executor_.forward(0, prompt.subspan(at, n), r);
                at += n;
            }
            out.rows = bf16_rows(executor_.logits(rows), rows, executor_.head_stream());
        } else {
            // The chunk path: calls of one chunk, each keeping the logit rows of the call's last
            // `rows` tokens that fall inside it (forward(chunk, r), as the upstream check runs it:
            // a head call of r rows takes the same route in both modes), read after each call
            // because the next call writes the same rows.
            const std::size_t first = prompt.size() - rows;
            for (std::size_t at = 0; at < prompt.size(); at += chunk_) {
                const std::size_t n   = std::min<std::size_t>(chunk_, prompt.size() - at);
                const std::size_t lo  = std::max(at, first);
                const std::uint32_t r = at + n > lo ? std::uint32_t(at + n - lo) : 0U;
                executor_.forward(0, prompt.subspan(at, n), r);
                if (r > 0) {
                    const auto part = bf16_rows(executor_.logits(r), r, executor_.head_stream());
                    out.rows.insert(out.rows.end(), part.begin(), part.end());
                }
            }
        }
        out.copied   = executor_.expert_stats().copied_bytes - copied;
        out.position = executor_.position(0);
        const std::array<std::uint32_t, 1> seq{0};
        executor_.decode(seq, std::span<const std::int32_t>(&next, 1));
        out.decoded = bf16_rows(executor_.logits(1), 1, executor_.head_stream());
        return out;
    }

private:
    hy4::Executor& executor_;
    std::uint32_t chunk_;
};

struct Case {
    std::string name;
    std::uint32_t n;
    std::uint32_t rows;
    bool near_limit = false;
};

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Hy4-Flash prompt spans: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    void* held = nullptr;
    if (const std::uint64_t mib = env_u64("NINFER_SPAN_HOLD_MIB", 0)) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(mib) << 20));
    }
    const artifact::Reader reader(artifact_path);
    hy4::LoadOptions load{.artifact = artifact_path};
    load.experts = env_str("NINFER_SPAN_EXPERTS") == "host" ? ExpertResidency::Host
                                                           : ExpertResidency::Disk;
    const std::string table_path = env_str("NINFER_SPAN_NGRAM_TABLE");
    load.engram_table = table_path;
    auto model = hy4::load_model(reader, load, device);

    const std::uint32_t chunk = std::uint32_t(env_u64("NINFER_SPAN_CHUNK", 256));
    hy4::ExecutorOptions options;
    options.prefill_chunk = chunk;
    options.max_context   = std::uint32_t(env_u64("NINFER_SPAN_MAX_CONTEXT", 40960));
    options.sequences     = 1;
    options.cuda_graphs   = true;
    options.draft_tokens  = 7;
    if (load.experts == ExpertResidency::Disk) {
        options.expert_disk.mirror     = env_str("NINFER_SPAN_MIRROR");
        options.expert_disk.cold_direct = true; // --expert-direct-io
        options.expert_dma_share        = 1.0F;  // --expert-dma-share 1
    }
    if (const std::string profile = env_str("NINFER_SPAN_PROFILE"); !profile.empty()) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        options.expert_profile = models::expert_profile(profile, model->info().artifact_id,
                                                        "hy4-flash", widths,
                                                        model->info().expert_counts);
    }
    if (const std::string dfly = env_str("NINFER_SPAN_DFLY_MODEL"); !dfly.empty()) {
        options.dfly_model_path = dfly;
        options.dfly_max_draft  = 7;
    }
    if (model->config().engram.enabled()) {
        const auto table = hy4::engram_table_source(reader, artifact_path, model->config(),
                                                    table_path, false);
        options.engram_table  = table.layout;
        options.engram_format = table.row_format;
        options.engram_read   = {.residency    = NgramResidency::Disk, // --ngram-residency disk
                                 .io           = NgramIo::Direct,      // --ngram-io direct
                                 .budget_bytes = std::uint64_t(128) << 20}; // --ngram-ram-mib 128
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();

    const std::uint32_t step    = executor.prompt_step();
    const std::uint32_t history = model->config().sliding_window + 100;
    std::cout << "prompt step " << step << ", chunk " << chunk << ", max_context "
              << options.max_context << ", history " << history << '\n';
    expect(step > chunk, "the executor runs prompt spans (prompt_step > prefill_chunk)");
    if (step <= chunk) { return 1; }

    // The original upstream check, unchanged: 3 chunks + 37 and 2 chunks + 5 tokens after a history
    // past the attention window, plus its fewer-expert-bytes expectation.
    if (env_str("NINFER_SPAN_ONLY").empty()) {
        failures += test::prompt_span_check(executor, history, chunk);
    }

    // Cases. Every one needs history + n + a decode step inside max_context, and says so.
    std::vector<Case> cases;
    for (const std::uint32_t n : {chunk - 1, chunk, chunk + 1, 2 * chunk - 1, 2 * chunk,
                                  2 * chunk + 1, 2048U, 2049U, 9216U, 10239U, 10240U}) {
        if (n >= 1 && n <= step) { cases.push_back({"n" + std::to_string(n), n, 1}); }
    }
    for (const std::uint32_t n : {chunk + 1, 2 * chunk + 1, 2048U}) {
        for (const std::uint32_t rows : {3U, chunk}) {
            if (rows <= n && n <= step) {
                cases.push_back({"n" + std::to_string(n) + "_rows" + std::to_string(rows), n, rows});
            }
        }
    }
    // Request-level: more than one call, fed as hy4_flash_core's feed_prompt feeds them.
    cases.push_back({"n" + std::to_string(step + 1) + "_request", step + 1, 1});
    cases.push_back({"n" + std::to_string(2 * step + 5) + "_request", 2 * step + 5, 1});
    if (env_u64("NINFER_SPAN_NEAR_LIMIT", 1) != 0) {
        for (const std::uint32_t n : {chunk + 1, 2048U}) {
            cases.push_back({"near_limit_n" + std::to_string(n), n, 1, true});
        }
    }
    const std::string only = env_str("NINFER_SPAN_ONLY");

    Rig rig(executor, chunk);
    const std::int32_t next   = test::wide_tokens(1, 301)[0];
    const auto domain         = std::int32_t(model->resources().public_token_count);
    const std::vector<std::int32_t> short_before = test::wide_tokens(history, 77);
    const std::vector<std::int32_t> short_prompt = test::wide_tokens(37, 5);

    // At rest: the ledger every case must return to, and a short request whose bits a later short
    // request, run after the widest spans, must reproduce.
    executor.reset(0);
    const Ledger rest = ledger(executor);
    const Outcome short_first = rig.run(short_before, short_prompt, 1, true, next);
    std::cout << "at rest: cache " << (rest.cache_bytes >> 20) << " MiB (" << rest.cache_slots
              << " slots), bank " << (rest.bank_bytes >> 20) << " MiB, free "
              << (rest.free_bytes >> 20) << " MiB\n";

    for (const Case& c : cases) {
        if (!only.empty() && c.name.rfind(only, 0) != 0) { continue; }
        // Context: the past, the tested prompt, the decode step, and two positions to spare.
        const std::uint32_t past = c.near_limit
                                       ? options.max_context - c.n - 2
                                       : history;
        if (std::uint64_t(past) + c.n + 2 > options.max_context) {
            std::cout << "SKIP " << c.name << ": needs " << (std::uint64_t(past) + c.n + 2)
                      << " of " << options.max_context << " context\n";
            continue;
        }
        const auto before = test::wide_tokens(past, 77);
        const auto prompt = test::wide_tokens(c.n, 900 + c.n);
        try {
            const Outcome spanned = rig.run(before, prompt, c.rows, true, next);
            const Outcome chunked = rig.run(before, prompt, c.rows, false, next);
            const std::string what = c.name + " (" + std::to_string(c.n) + " tokens, " +
                                     std::to_string(c.rows) + " rows after " +
                                     std::to_string(past) + ")";
            expect(spanned.position == past + c.n && chunked.position == spanned.position,
                   what + ": ends at its last token");
            expect(spanned.rows.size() == chunked.rows.size() && !spanned.rows.empty(),
                   what + ": both runs return the same rows");
            const std::size_t vocab = spanned.rows.size() / std::max<std::uint32_t>(1, c.rows);
            double worst            = 0;
            std::uint32_t argmax_differs = 0;
            for (std::uint32_t r = 0; r < c.rows && (r + 1) * vocab <= spanned.rows.size(); ++r) {
                const std::vector<float> a(spanned.rows.begin() + std::ptrdiff_t(r * vocab),
                                           spanned.rows.begin() + std::ptrdiff_t((r + 1) * vocab));
                const std::vector<float> b(chunked.rows.begin() + std::ptrdiff_t(r * vocab),
                                           chunked.rows.begin() + std::ptrdiff_t((r + 1) * vocab));
                if (test::wide_argmax(a, domain) != test::wide_argmax(b, domain)) { ++argmax_differs; }
                for (std::size_t v = 0; v < vocab; ++v) {
                    worst = std::max(worst, double(std::fabs(a[v] - b[v])));
                }
            }
            if (c.rows == 1) {
                expect(spanned.rows == chunked.rows, what + ": its logit row equals the chunks'");
            } else {
                expect(argmax_differs == 0, what + ": every logit row has the chunks' argmax");
                std::cout << what << ": largest logit difference " << worst << " over " << c.rows
                          << " rows\n";
            }
            expect(spanned.decoded == chunked.decoded,
                   what + ": the decode step after it equals the chunks'");
            // A multi-chunk span copies a layer's missing experts once, not once a chunk. Only
            // meaningful for several chunks (and not for the near-limit cases, whose past dominates).
            if (!c.near_limit && c.n >= 4 * chunk && c.n <= step) {
                expect(4 * spanned.copied < 3 * chunked.copied,
                       what + ": copies fewer expert bytes than its chunks one after another");
            }
            // The ledger after the case: the cache regrown, the second bank unmapped, no memory
            // stranded. A reset also releases the KV the call grew.
            executor.reset(0);
            const Ledger after = ledger(executor);
            expect(after.bank_bytes == rest.bank_bytes, what + ": the second bank is unmapped again");
            expect(after.cache_bytes + (16ULL << 20) >= rest.cache_bytes,
                   what + ": the expert cache is back to its size at rest (within 16 MiB)");
            expect(after.free_bytes + (32ULL << 20) >= rest.free_bytes,
                   what + ": no device memory stranded (within 32 MiB)");
            std::cout << what << ": rows " << (spanned.rows == chunked.rows ? "equal" : "DIFFER")
                      << ", decode " << (spanned.decoded == chunked.decoded ? "equal" : "DIFFER")
                      << ", copied " << (spanned.copied >> 20) << " MiB against "
                      << (chunked.copied >> 20) << " MiB, cache "
                      << (after.cache_bytes >> 20) << " MiB, free " << (after.free_bytes >> 20)
                      << " MiB\n";
        } catch (const std::exception& e) {
            expect(false, c.name + ": threw " + e.what());
            // Whatever it threw, the next case starts from a ledger that must still be at rest.
            executor.reset(0);
            const Ledger after = ledger(executor);
            expect(after.bank_bytes == rest.bank_bytes &&
                       after.cache_bytes + (16ULL << 20) >= rest.cache_bytes,
                   c.name + ": the ledger returned to rest after the failure");
        }
    }

    // A final short request, after every wide one: the same bits as before them.
    const Outcome short_last = rig.run(short_before, short_prompt, 1, true, next);
    expect(short_last.rows == short_first.rows && short_last.decoded == short_first.decoded &&
               short_last.position == short_first.position,
           "a final short request leaves the bits it left before the wide ones");
    executor.reset(0);
    const Ledger done = ledger(executor);
    expect(done.bank_bytes == rest.bank_bytes && done.cache_bytes + (16ULL << 20) >= rest.cache_bytes,
           "the ledger is at rest after the whole run");
    if (held != nullptr) { CUDA_CHECK(cudaFree(held)); }

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Hy4-Flash prompt spans\n";
    return failures == 0 ? 0 : 1;
}
