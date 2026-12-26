// Hy4-Flash: prompt spans with host or disk experts on a real artifact (skipped without one), as
// tests/models/prompt_span_check.h checks them, plus the span-size boundaries this fork's sweep
// budget decides. Ported from iamwavecut/ninfer-all PR #1425's
// tests/models/hy4_flash/test_prompt_span_real.cpp (429f9dac3, Apache-2.0) and extended for
// Milestone 5 track T1.
//
//   NINFER_HY4_FLASH_ARTIFACT  a .ninfer of the family with its Engram table
//   NINFER_SPAN_EXPERTS        host (the default) or disk
//   NINFER_SPAN_CACHE_MIB      a fixed expert cache (the span's rows then stay on the device);
//                              unset, an automatic cache (elastic where the device allows), which
//                              lends a span its rows
//   NINFER_SPAN_HOLD_MIB       device memory held before the model loads, so that an automatic
//                              cache lacks experts (beside one that holds them all, spans are off)
//   NINFER_SPAN_CHUNK          the executor's prefill_chunk (the sweep's tile; default 512)
//   NINFER_SPAN_BOUNDARY       also check chunk-1, chunk and chunk+1 token spans and a final short
//                              request (default on; 0 to skip)
//
// The span must compute the bits its chunks compute one after another, and copy fewer expert
// bytes than they do. This test needs a device and a real artifact: it is delivered unrun.
#include "../prompt_span_check.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = ninfer::models::hy4_flash;

// A span of `n` tokens and the same tokens chunk by chunk, from a history of `history` tokens:
// the two leave the same logit row, the same position and the same next decode step.
int boundary_check(hy4::Executor& executor, std::uint32_t history, std::uint32_t chunk,
                   std::uint32_t n, std::uint32_t seed) {
    int failures      = 0;
    const auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::cerr << "FAIL " << what << '\n';
            ++failures;
        }
    };
    const std::vector<std::int32_t> before = wide_tokens(history, 77);
    const std::int32_t next                = wide_tokens(1, 301)[0];
    const std::vector<std::int32_t> prompt = wide_tokens(n, seed);
    struct Result {
        std::vector<float> logits, decoded;
        std::uint32_t position = 0;
    };
    const auto run = [&](bool span) {
        executor.reset(0);
        const std::span<const std::int32_t> past(before);
        for (std::size_t at = 0; at < past.size(); at += chunk) {
            executor.forward(0, past.subspan(at, std::min<std::size_t>(chunk, past.size() - at)),
                             0);
        }
        const std::span<const std::int32_t> tokens(prompt);
        if (span) {
            executor.forward(0, tokens, 1);
        } else {
            for (std::size_t at = 0; at < tokens.size(); at += chunk) {
                const std::size_t part = std::min<std::size_t>(chunk, tokens.size() - at);
                executor.forward(0, tokens.subspan(at, part), at + part == tokens.size() ? 1 : 0);
            }
        }
        Result r;
        r.logits   = shared_logits(executor, 1)[0];
        r.position = executor.position(0);
        const std::array<std::uint32_t, 1> rows{0};
        executor.decode(rows, std::span<const std::int32_t>(&next, 1));
        r.decoded = shared_logits(executor, 1)[0];
        return r;
    };
    const Result spanned = run(true), chunked = run(false);
    const std::string what = "a span of " + std::to_string(n) + " tokens";
    expect(spanned.position == history + n && chunked.position == spanned.position,
           what + " ends at its last token");
    expect(spanned.logits == chunked.logits, what + ": its logit row equals the chunks'");
    expect(spanned.decoded == chunked.decoded,
           what + ": the decode step after it equals the chunks'");
    std::cout << what << " after " << history << ": logits "
              << (spanned.logits == chunked.logits ? "equal" : "differ") << ", next decode "
              << (spanned.decoded == chunked.decoded ? "equal" : "differ") << '\n';
    return failures;
}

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
    if (const char* mib = std::getenv("NINFER_SPAN_HOLD_MIB")) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(std::stoull(mib)) << 20));
    }
    const artifact::Reader reader(artifact_path);
    hy4::LoadOptions load{.artifact = artifact_path};
    const char* place = std::getenv("NINFER_SPAN_EXPERTS");
    load.experts = place != nullptr && std::string_view(place) == "disk" ? ExpertResidency::Disk
                                                                         : ExpertResidency::Host;
    auto model   = hy4::load_model(reader, load, device);
    const std::uint32_t history = model->config().sliding_window + 100;
    hy4::ExecutorOptions options;
    std::uint32_t chunk = 512;
    if (const char* env = std::getenv("NINFER_SPAN_CHUNK"); env && env[0]) {
        chunk = std::uint32_t(std::stoul(env));
    }
    options.prefill_chunk = chunk;
    options.max_context   = history + 8 * options.prefill_chunk;
    options.sequences     = 1;
    if (const char* mib = std::getenv("NINFER_SPAN_CACHE_MIB")) {
        options.expert_cache_bytes = std::stoull(mib) << 20;
    }
    if (model->config().engram.enabled()) {
        const auto table =
            hy4::engram_table_source(reader, artifact_path, model->config(), {}, false);
        options.engram_table  = table.layout;
        options.engram_format = table.row_format;
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();
    int failures = test::prompt_span_check(executor, history, options.prefill_chunk);

    const char* boundary = std::getenv("NINFER_SPAN_BOUNDARY");
    if (boundary == nullptr || std::string_view(boundary) != "0") {
        // The span-size boundaries the sweep budget decides: one token short of a chunk, a chunk,
        // one token past it, and the largest span the context allows. A request of a chunk or
        // less is not a span, so the first two only prove that the direct path still answers.
        const std::uint32_t step = executor.prompt_step();
        for (const std::uint32_t n : {chunk - 1, chunk, chunk + 1}) {
            if (n == 0 || n > step) { continue; }
            failures += boundary_check(executor, history, chunk, n, 900 + n);
        }
        const std::uint32_t wide = std::min(step, 8 * chunk);
        if (wide > chunk) { failures += boundary_check(executor, history, chunk, wide, 1900); }
        // A final short request after the wide ones: the ledger is back where it was.
        failures += boundary_check(executor, history, chunk, std::max<std::uint32_t>(1, chunk / 4),
                                   2900);
    }

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Hy4-Flash prompt spans\n";
    return failures == 0 ? 0 : 1;
}
