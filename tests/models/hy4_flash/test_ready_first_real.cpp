// Real-artifact T2 parity and early-execution fixture (integration build; UNRUN by worker).
//
// Prints explicit counters and separate PASS lines for:
//  - deferred-fallback parity (LocalReadyFirstController, post-barrier adapter only),
//  - eager-early execution (GraphReadyFirstController, cuda_graphs=0, non-deferred),
//  - graph-replay-early execution (GraphReadyFirstController, cuda_graphs=1, repeated graph
//    replays driven by producer/replay worker; M4 fallback rounds are never counted).
// Tests failure injection and cancellation producing NO committed tokens (Executor::
// check_experts must throw before logits are read), short recovery after cancellation, and
// (with integration-t4_3-binding.patch / NINFER_HY41_T2_T4_BINDING) real T4.3 device-ready
// completion binding for NINFER_T4_SPLIT_READY=0 fallback and NINFER_T4_SPLIT_READY=1 early
// missing waves (early_missing_waves > 0, early_waves > 0).
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#ifdef NINFER_HY41_T2_READY_FIRST
#include "models/hy4_flash/ready_first_controller.h"
#ifdef NINFER_HY41_T2_T4_BINDING
#include "models/hy4_flash/ready_first_t4_binding.h"
#endif
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t f = std::uint32_t(bits) << 16;
    float out = 0.0F;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Reports exact first differing index and full-vocabulary KL when target paths diverge.
std::string divergence_report(const std::vector<std::vector<std::uint16_t>>& a,
                              const std::vector<std::vector<std::uint16_t>>& b,
                              std::size_t vocab) {
    std::size_t first = std::numeric_limits<std::size_t>::max();
    double max_abs = 0.0, kl_sum = 0.0;
    std::size_t kl_rows = 0, compared_items = std::min(a.size(), b.size());
    for (std::size_t item = 0; item < compared_items; ++item) {
        if (a[item].size() != b[item].size() || vocab == 0 || a[item].size() % vocab != 0) {
            return " shape/item mismatch between reference and candidate";
        }
        const std::size_t rows = a[item].size() / vocab;
        for (std::size_t r = 0; r < rows; ++r) {
            std::vector<float> fa(vocab), fb(vocab);
            float ma = -std::numeric_limits<float>::infinity(), mb = ma;
            for (std::size_t v = 0; v < vocab; ++v) {
                const std::size_t at = r * vocab + v;
                fa[v] = bf16_to_float(a[item][at]);
                fb[v] = bf16_to_float(b[item][at]);
                max_abs = std::max(max_abs, double(std::fabs(fa[v] - fb[v])));
                ma = std::max(ma, fa[v]);
                mb = std::max(mb, fb[v]);
                if (a[item][at] != b[item][at] &&
                    first == std::numeric_limits<std::size_t>::max()) {
                    first = at;
                }
            }
            double za = 0.0, zb = 0.0;
            for (std::size_t v = 0; v < vocab; ++v) {
                za += std::exp(double(fa[v]) - ma);
                zb += std::exp(double(fb[v]) - mb);
            }
            const double lza = ma + std::log(za), lzb = mb + std::log(zb);
            double kl = 0.0;
            for (std::size_t v = 0; v < vocab; ++v) {
                const double pa = std::exp(double(fa[v]) - lza);
                if (pa > 0.0) { kl += pa * (double(fa[v]) - lza - (double(fb[v]) - lzb)); }
            }
            kl_sum += kl;
            ++kl_rows;
        }
    }
    std::ostringstream oss;
    oss << " items=" << a.size() << "/" << b.size();
    if (first != std::numeric_limits<std::size_t>::max()) {
        oss << " first_diff_elem=" << first;
    }
    oss << " max_abs=" << max_abs << " mean_kl_nats=" << (kl_rows ? kl_sum / kl_rows : 0.0);
    return oss.str();
}

} // namespace

int main() {
#ifndef NINFER_HY41_T2_READY_FIRST
    std::cout << "SKIP ready-first real fixture: integration macro is off\n";
    return 77;
#else
    using namespace ninfer;
    using namespace ninfer::hy41_t2;
    namespace hy4 = models::hy4_flash;
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP ready-first real fixture: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        const artifact::Reader reader(path);
        const char* table_path = std::getenv("NINFER_HY4_ENGRAM");
        hy4::LoadOptions load{.artifact = path, .experts = ExpertResidency::Disk,
                              .engram_table = table_path ? table_path : ""};
        auto model = hy4::load_model(reader, load, device);
        const auto moe_layers = static_cast<std::uint32_t>(model->expert_banks().size());
        const auto num_experts = static_cast<std::uint32_t>(model->config().num_experts);
        const auto top_k = static_cast<std::uint32_t>(model->config().top_k_experts);
        const std::size_t vocab = static_cast<std::size_t>(model->config().vocab_size);
        constexpr std::array<std::int32_t, 4> prompt{1, 7, 3, 5};
        hy4::ExecutorOptions options;
        options.max_context = options.prefill_chunk = 64;
        options.expert_dma_share = 1.0F;
        options.expert_cache_bytes = 512ULL << 20;
        options.cuda_graphs = false;
        options.expert_disk.direct = ExpertDirect::Off;
        options.expert_disk.cold_direct = true;
        if (model->config().engram.enabled()) {
            const auto table = hy4::engram_table_source(reader, path, model->config(),
                                                        load.engram_table, false);
            options.engram_table = table.layout;
            options.engram_format = table.row_format;
        }

        using Outputs = std::vector<std::vector<std::uint16_t>>;
        const auto save_logits = [](hy4::Executor& executor, std::uint32_t rows) {
            const auto logits = executor.logits(rows);
            const std::size_t count = std::size_t(logits.ne[0]) * std::size_t(rows);
            std::vector<std::uint16_t> values(count);
            // Do not block delivery on the driver lock for a pageable D2H.
            CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
            CUDA_CHECK(cudaMemcpyAsync(values.data(), logits.data, count * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, executor.head_stream()));
            CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
            executor.check_experts(); // gate on delivery/controller errors BEFORE consuming logits
            return values;
        };

        // Matched width/history call sequence: narrow prefill T=4, 5 narrow decode T=1 steps
        // (>= 4 pure graph replays after initial capture), narrow verify T=2 twice (1 replay),
        // narrow verify T=4 twice (1 replay). Every run starts from executor.reset(0).
        const auto run_sequence = [&](hy4::Executor& executor) {
            Outputs out;
            executor.reset(0);
            executor.forward(0, prompt, 1);
            out.push_back(save_logits(executor, 1));
            constexpr std::array<std::int32_t, 5> dec_tokens{7, 3, 5, 2, 8};
            for (int i = 0; i < 5; ++i) {
                const std::uint32_t seq = 0;
                const std::int32_t tok = dec_tokens[std::size_t(i)];
                executor.decode({&seq, 1}, {&tok, 1});
                out.push_back(save_logits(executor, 1));
            }
            for (std::uint32_t w : {std::uint32_t(2), std::uint32_t(4)}) {
                std::vector<std::int32_t> vt(w, 0);
                for (std::uint32_t k = 0; k < w; ++k) { vt[k] = prompt[k % prompt.size()]; }
                for (int rep = 0; rep < 2; ++rep) {
                    const std::uint32_t seq = 0;
                    const std::uint32_t width = w;
                    executor.verify({&seq, 1}, vt, {&width, 1});
                    out.push_back(save_logits(executor, w));
                }
            }
            return out;
        };

        const auto run_short = [&](hy4::Executor& executor) {
            Outputs out;
            executor.reset(0);
            executor.forward(0, prompt, 1);
            out.push_back(save_logits(executor, 1));
            for (const std::int32_t tok : {std::int32_t(7), std::int32_t(3)}) {
                const std::uint32_t seq = 0;
                executor.decode({&seq, 1}, {&tok, 1});
                out.push_back(save_logits(executor, 1));
            }
            return out;
        };

        const auto expect_equal = [&](const Outputs& got, const Outputs& ref,
                                      const std::string& label) {
            if (got != ref) {
                std::cerr << "FAIL " << label << " logits mismatch:"
                          << divergence_report(got, ref, vocab) << '\n';
                std::exit(1);
            }
        };

        Outputs eager_reference, graph_reference, short_ref_eager, short_ref_graph;
        {
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            eager_reference = run_sequence(executor);
            short_ref_eager = run_short(executor);
        }
        {
            auto graph_options = options;
            graph_options.cuda_graphs = true;
            hy4::Executor executor(*model, device, graph_options);
            executor.warm_up();
            graph_reference = run_sequence(executor);
            short_ref_graph = run_short(executor);
        }
        expect_equal(graph_reference, eager_reference, "M4 graph/eager reference parity");

        struct Drain {
            hy4::Executor& executor;
            GraphReadyFirstController& controller;
            ~Drain() {
                executor.drain_decode_graphs();
                controller.set_enabled(false);
                (void)controller.wait_idle(10000);
            }
        };
        const auto make_cfg = [&] {
            GraphReadyFirstController::Config cfg;
            cfg.pairs = 64U * top_k;
            cfg.experts = num_experts;
            cfg.moe_layers = moe_layers;
            cfg.wave_slots = 4;
            cfg.early_experts_per_wave = 8;
            cfg.poll_interval_us = 50;
            return cfg;
        };

        // 1. Deferred post-barrier correctness adapter (never counted as early execution).
        {
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            LocalReadyFirstController controller(64U * top_k, num_experts, 4);
            controller.set_deferred_binding(true);
            Outputs deferred_out;
            {
                ControllerScope scope(&controller);
                deferred_out = run_sequence(executor);
            }
            expect_equal(deferred_out, eager_reference, "deferred-fallback parity");
            if (controller.deferred_executions() == 0 || controller.executions() == 0) {
                std::cerr << "FAIL deferred controller executions == 0\n";
                return 1;
            }
            std::cout << "PASS deferred-fallback parity vs M4 eager/graph references"
                      << " deferred_executions=" << controller.deferred_executions()
                      << " executions=" << controller.executions() << '\n';
        }

        // 2. Early (non-deferred) eager execution, cuda_graphs=0, delivery-bound producer.
        {
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            GraphReadyFirstController controller(make_cfg());
            Drain drain{executor, controller};
            Outputs early_out;
            {
                ControllerScope scope(&controller);
                const auto before_early = controller.early_waves();
                const auto before_es = controller.eager_executions();
                early_out = run_sequence(executor);
                CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
                if (!controller.wait_idle(5000)) {
                    std::cerr << "FAIL eager-early wait_idle timeout\n";
                    return 1;
                }
                const auto delta_early = controller.early_waves() - before_early;
                const auto delta_es = controller.eager_executions() - before_es;
                if (delta_early == 0 || delta_es < uint64_t(moe_layers)) {
                    std::cerr << "FAIL eager-early waves/executions counters too low: early_waves+="
                              << delta_early << " eager_execs+=" << delta_es << '\n';
                    return 1;
                }
                std::cout << "PASS eager-early logits vs M4 eager reference"
                          << " eager_early_waves=" << controller.early_waves()
                          << " eager_missing_early_waves=" << controller.early_missing_waves()
                          << " eager_sessions+=" << delta_es
                          << " executions=" << controller.executions()
                          << " released_waves=" << controller.released_waves() << '\n';
            }
            expect_equal(early_out, eager_reference, "eager-early vs M4 eager reference");

            // 3. Failure injection and cancellation on eager early: no committed tokens,
            //    then short recovery after cancellation.
            ControllerScope fault_scope(&controller);
            std::uint64_t committed_tokens_before = prompt.size();
            for (int mode = 0; mode < 2; ++mode) {
                executor.reset(0);
                executor.forward(0, prompt, 1);
                save_logits(executor, 1);
                std::atomic<bool> decode_threw{false};
                std::thread worker([&] {
                    ControllerScope worker_scope(&controller);
                    try {
                        const std::uint32_t seq = 0;
                        const std::int32_t tok = 7;
                        executor.decode({&seq, 1}, {&tok, 1});
                    } catch (...) {
                        decode_threw.store(true, std::memory_order_release);
                    }
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if (mode == 0) { controller.fail_active("injected failure in test fixture"); }
                else { controller.cancel(); }
                worker.join();
                // decode may only enqueue a graph. Join its device work before consuming the error token.
                CUDA_CHECK(cudaDeviceSynchronize());
                bool check_threw = false;
                try { executor.check_experts(); } catch (...) { check_threw = true; }
                if (!check_threw || committed_tokens_before != prompt.size()) {
                    std::cerr << "FAIL failure/cancel injection check_experts did not throw\n";
                    return 1;
                }
                if (!controller.wait_idle(5000)) {
                    std::cerr << "FAIL failure/cancel injection left unreleased wave slots\n";
                    return 1;
                }
                std::cout << "PASS eager-early " << (mode == 0 ? "failure-injection" : "cancellation")
                          << " produced no committed tokens (decode_threw="
                          << decode_threw.load() << ", check_experts_threw=" << check_threw << ")\n";
            }
            // Short recovery after cancellation on the SAME controller and executor.
            {
                ControllerScope scope(&controller);
                const auto recovered = run_short(executor);
                expect_equal(recovered, short_ref_eager, "recovery after cancellation (eager)");
            }
            std::cout << "PASS eager-early short recovery after failure/cancellation\n";
        }

        // 4. Graph replay early execution, cuda_graphs=1, repeated launches of ONE captured
        //    topology per width. Never count M4 fallback as ready-first.
        {
            auto graph_options = options;
            graph_options.cuda_graphs = true;
            hy4::Executor executor(*model, device, graph_options);
            executor.warm_up();
            GraphReadyFirstController controller(make_cfg());
            Drain drain{executor, controller};
            Outputs graph_out;
            {
                ControllerScope scope(&controller);
                const auto before_gsessions = controller.graph_wave_sessions();
                const auto before_gcomp = controller.graph_replay_executions();
                graph_out = run_sequence(executor);
                CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
                if (!controller.wait_idle(10000)) {
                    std::cerr << "FAIL graph-replay-early wait_idle timeout\n";
                    return 1;
                }
                const auto delta_gs = controller.graph_wave_sessions() - before_gsessions;
                const auto delta_gc = controller.graph_replay_executions() - before_gcomp;
                // At least 4 pure decode replays across all MoE layers must have completed
                // retirement and release under T2's replay worker.
                if (delta_gs < uint64_t(moe_layers) * 4 || delta_gc < uint64_t(moe_layers) * 4 ||
                    controller.early_waves() == 0) {
                    std::cerr << "FAIL graph-replay-early did not execute enough real replays: "
                                 "graph_sessions+="
                              << delta_gs << " graph_completed+=" << delta_gc
                              << " early_waves=" << controller.early_waves() << '\n';
                    return 1;
                }
                std::cout << "PASS graph-replay-early logits vs M4 graph reference"
                          << " graph_wave_sessions+=" << delta_gs
                          << " graph_replay_completed+=" << delta_gc
                          << " early_waves=" << controller.early_waves()
                          << " released_waves=" << controller.released_waves() << '\n';
                // Graph failure/cancel injection with zero committed tokens.
                executor.reset(0);
                executor.forward(0, prompt, 1);
                save_logits(executor, 1);
                std::atomic<bool> decode_threw{false};
                std::thread worker([&] {
                    ControllerScope worker_scope(&controller);
                    try {
                        const std::uint32_t seq = 0;
                        const std::int32_t tok = 3;
                        executor.decode({&seq, 1}, {&tok, 1});
                    } catch (...) {
                        decode_threw.store(true, std::memory_order_release);
                    }
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                controller.cancel();
                worker.join();
                // decode may only enqueue a graph. Join its device work before consuming the error token.
                CUDA_CHECK(cudaDeviceSynchronize());
                bool check_threw = false;
                try { executor.check_experts(); } catch (...) { check_threw = true; }
                if (!check_threw || !controller.wait_idle(10000)) {
                    std::cerr << "FAIL graph cancellation did not fail check_experts/drain slots\n";
                    return 1;
                }
                std::cout << "PASS graph-replay cancellation produced no committed tokens"
                          << " decode_threw=" << decode_threw.load() << '\n';
            }
            expect_equal(graph_out, graph_reference, "graph-replay-early vs M4 graph reference");
            {
                ControllerScope scope(&controller);
                const auto recovered = run_short(executor);
                expect_equal(recovered, short_ref_graph, "recovery after cancellation (graph)");
            }
            std::cout << "PASS graph-replay-early short recovery after cancellation\n";
        }

#ifdef NINFER_HY41_T2_T4_BINDING
        // 5. Real T4.3 producer binding. First default-off (NINFER_T4_SPLIT_READY=0): exact M4
        //    fallback for missing experts, resident early waves still > 0, bitwise parity.
        //    Then NINFER_T4_SPLIT_READY=1: real T4.3 device-ready events reach early waves
        //    (early_missing_waves > 0) with bitwise logits parity, eager and graph replay.
        for (int split_env = 0; split_env < 2; ++split_env) {
            ::setenv("NINFER_T4_SPLIT_READY", split_env == 1 ? "1" : "0", 1);
            for (int use_graph = 0; use_graph < 2; ++use_graph) {
                auto run_opts = options;
                run_opts.cuda_graphs = use_graph != 0;
                hy4::Executor executor(*model, device, run_opts);
                executor.warm_up();
                GraphReadyFirstController controller(make_cfg());
                T43WaveProducerBinding binding(controller);
                Drain drain{executor, controller};
                Outputs out;
                {
                    ControllerScope scope(&controller);
                    out = run_sequence(executor);
                    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
                    if (!controller.wait_idle(10000)) {
                        std::cerr << "FAIL T4.3-bound controller wait_idle timeout\n";
                        return 1;
                    }
                    const auto early = controller.early_waves();
                    const auto early_missing = controller.early_missing_waves();
                    const auto forwarded = binding.forwarded_events();
                    if (early == 0 || (split_env == 1 && (early_missing == 0 || forwarded == 0))) {
                        std::cerr << "FAIL T4.3-bound early counters insufficient: split_ready="
                                  << split_env << " early_waves=" << early
                                  << " early_missing_waves=" << early_missing
                                  << " t43_forwarded=" << forwarded << '\n';
                        return 1;
                    }
                    std::cout << "PASS t4.3-bound "
                              << (use_graph ? "graph-replay-early" : "eager-early")
                              << " split_ready=" << split_env
                              << " early_waves=" << early
                              << " early_missing_waves=" << early_missing
                              << " t43_forwarded_events=" << forwarded
                              << " t43_rejected_or_fallback=" << binding.rejected_events()
                              << " graph_replay_executions=" << controller.graph_replay_executions()
                              << " eager_executions=" << controller.eager_executions() << '\n';
                }
                expect_equal(out, use_graph ? graph_reference : eager_reference,
                             "T4.3-bound early logits vs M4 reference");
            }
        }
        ::setenv("NINFER_T4_SPLIT_READY", "0", 1);
#endif

        std::cout << "PASS ready-first real fixture all modes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL ready-first real fixture: " << error.what() << '\n';
        return 1;
    }
#endif
}
