// Real Hy4 graph/phase integration fixture (UNRUN on T3; requires the artifact and a CUDA device).
// It exercises same-width decode and verification in both capture orders, with DMA-only expert
// delivery and no trace sink. The assertions are on the actual delivery policy snapshot and on
// graph cache/replay diagnostics, not on eviction counts.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = models::hy4_flash;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); }
    else { unsetenv(name); }
#endif
}

void run_order(const hy4::Model& model, DeviceContext& device, bool verify_first) {
    hy4::ExecutorOptions options;
    options.max_context = options.prefill_chunk = 32;
    options.expert_dma_share = 1.0F; // no CPU products, as in the live DMA-only configuration
    options.expert_cache_bytes = 512ULL << 20;
    options.cuda_graphs = true;
    options.draft_tokens = 1;
    options.sequences = 1;
    hy4::Executor executor(model, device, options);
    executor.warm_up();
    constexpr std::array<std::int32_t, 9> prompt{1, 7, 3, 5, 2, 8, 6, 4, 9};
    executor.forward(0, prompt, 1);

    // Invalid row geometry is rejected before a journal is opened or any device work is launched.
    {
        const std::uint32_t sequence[1]{0};
        const std::int32_t token[1]{prompt[0]};
        const std::uint32_t bad_width[1]{2};
        bool refused = false;
        try {
            executor.verify(std::span<const std::uint32_t>(sequence, 1),
                            std::span<const std::int32_t>(token, 1),
                            std::span<const std::uint32_t>(bad_width, 1));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused, "mismatched verify widths were not rejected");
        require(executor.policy_snapshot().tier.spec_rounds_journaled == 0,
                "invalid verify geometry opened a journal");
    }

    const auto verify = [&]() {
        const auto before = executor.policy_snapshot();
        const std::uint32_t sequence[1]{0};
        const std::int32_t token[1]{prompt[0]};
        const std::uint32_t width[1]{1};
        const std::uint32_t accepted[1]{1};
        executor.verify(std::span<const std::uint32_t>(sequence, 1),
                        std::span<const std::int32_t>(token, 1),
                        std::span<const std::uint32_t>(width, 1));
        executor.commit(std::span<const std::uint32_t>(sequence, 1),
                        std::span<const std::uint32_t>(accepted, 1));
        executor.spec_commit(std::span<const std::uint32_t>(accepted, 1));
        const auto after = executor.policy_snapshot();
        require(!after.layer_offsets.empty(), "real fixture has no delivery layers");
        const std::size_t layers = after.layer_offsets.size() - 1;
        require(layers != 0, "real fixture has no delivery layers");
        require(after.tier.spec_committed_pairs - before.tier.spec_committed_pairs ==
                    16ULL * layers,
                "real Hy4 verify did not learn every committed pair exactly once");
        require(after.tier.spec_rejected_pairs == before.tier.spec_rejected_pairs,
                "one-column real verify unexpectedly reported rejected pairs");
        require(after.tier.spec_rounds_stale == before.tier.spec_rounds_stale &&
                    after.tier.spec_rounds_incomplete == before.tier.spec_rounds_incomplete &&
                    after.tier.spec_calls_unjournaled == before.tier.spec_calls_unjournaled &&
                    after.tier.spec_rounds_discarded == before.tier.spec_rounds_discarded,
                "real valid verify had a journal discard/stale/incomplete/unjournaled event");
        executor.check_experts();
    };
    const auto decode = [&]() {
        const auto before = executor.policy_snapshot();
        const std::uint32_t sequence[1]{0};
        const std::int32_t token[1]{prompt[1]};
        executor.decode(std::span<const std::uint32_t>(sequence, 1),
                        std::span<const std::int32_t>(token, 1));
        const auto after = executor.policy_snapshot();
        require(after.tier.decode_routes > before.tier.decode_routes,
                "real decode did not learn through the Decode phase");
        executor.check_experts();
    };

    if (verify_first) {
        verify();
        decode();
    } else {
        decode();
        verify();
    }
    // Repeat both operations at the same width. The first use of each phase captures; these uses
    // must replay the phase's own graph, not the other phase's graph.
    if (verify_first) {
        verify();
        decode();
    } else {
        decode();
        verify();
    }
    require(executor.graph_cached(1, hy4::Executor::Phase::Decode) &&
                executor.graph_cached(1, hy4::Executor::Phase::Speculative),
            "same-width phase graphs were not independently captured");
    require(executor.graph_cache_size() == 2, "unexpected Hy4 graph cache population");
    require(executor.graph_replay_count() >= 2, "same-width graph replay was not exercised");
}


void run_wide_verify(const hy4::Model& model, DeviceContext& device) {
    hy4::ExecutorOptions options;
    options.max_context = options.prefill_chunk = 32;
    options.expert_dma_share = 1.0F;
    options.expert_cache_bytes = 512ULL << 20;
    options.cuda_graphs = true; // T=9 is intentionally eager; the mini-bank path is the target
    options.draft_tokens = 8;
    options.sequences = 1;
    hy4::Executor executor(model, device, options);
    executor.warm_up();
    constexpr std::array<std::int32_t, 9> prompt{1, 7, 3, 5, 2, 8, 6, 4, 9};
    executor.forward(0, prompt, 1);
    const auto before = executor.policy_snapshot();
    const std::uint32_t sequence[1]{0};
    const std::uint32_t width[1]{9};
    const std::uint32_t accepted[1]{1};
    executor.verify(std::span<const std::uint32_t>(sequence, 1),
                    std::span<const std::int32_t>(prompt.data(), prompt.size()),
                    std::span<const std::uint32_t>(width, 1));
    executor.commit(std::span<const std::uint32_t>(sequence, 1),
                    std::span<const std::uint32_t>(accepted, 1));
    executor.spec_commit(std::span<const std::uint32_t>(accepted, 1));
    const auto after = executor.policy_snapshot();
    require(!after.layer_offsets.empty(), "wide real fixture has no delivery layers");
    const std::size_t layers = after.layer_offsets.size() - 1;
    require(after.last_sweep_speculative,
            "wide real verify did not execute the mini-bank speculative binding");
    require(after.tier.spec_committed_pairs - before.tier.spec_committed_pairs == 16ULL * layers &&
                after.tier.spec_rejected_pairs - before.tier.spec_rejected_pairs == 128ULL * layers,
            "wide real verify committed/rejected multiplicities are wrong");
    require(after.tier.spec_rounds_stale == before.tier.spec_rounds_stale &&
                after.tier.spec_rounds_incomplete == before.tier.spec_rounds_incomplete &&
                after.tier.spec_calls_unjournaled == before.tier.spec_calls_unjournaled &&
                after.tier.spec_rounds_discarded == before.tier.spec_rounds_discarded,
            "wide real verify had an unexpected journal event");
    executor.check_experts();
}

} // namespace

int main() {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    set_env("NINFER_COST_TIER", nullptr);
    set_env("NINFER_HY4_MINI_BANK", "64");
    set_env("NINFER_NO_GRAPH", nullptr);
    set_env("NINFER_NO_VERIFY_GRAPH", nullptr);
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Hy4-Flash T3 graph phases: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        const artifact::Reader reader(path);
        const char* table_path = std::getenv("NINFER_HY4_ENGRAM");
        hy4::LoadOptions load{.artifact = path, .experts = ExpertResidency::Disk,
                              .engram_table = table_path ? table_path : ""};
        auto model = hy4::load_model(reader, load, device);
        run_order(*model, device, false);
        run_order(*model, device, true);
        run_wide_verify(*model, device);
        std::cout << "PASS Hy4-Flash T3 same-width graph phases (both orders)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL Hy4-Flash T3 graph phases: " << error.what() << '\n';
        return 1;
    }
}
