// Real-artifact T2 parity fixture, adapted from test_cached_experts_real.cpp.
// The deferred controller waits for M4's real delivery barrier before reading
// routes, so this is a correctness comparison, not an early-I/O benchmark.
// A graph-capable T4 controller is a separate integration binding; this test
// does not label M4's graph fallback as ready-first graph execution.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#ifdef NINFER_HY41_T2_READY_FIRST
#include "models/hy4_flash/ready_first_controller.h"
#endif

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

int main() {
#ifndef NINFER_HY41_T2_READY_FIRST
    std::cout << "SKIP ready-first real fixture: integration macro is off\n";
    return 77;
#else
    using namespace ninfer;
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
        constexpr std::array<std::int32_t, 9> prompt{1, 7, 3, 5, 2, 8, 6, 4, 9};
        hy4::ExecutorOptions options;
        options.max_context = options.prefill_chunk = 32;
        options.expert_dma_share = 1.0F;
        options.expert_cache_bytes = 512ULL << 20;
        options.cuda_graphs = false;
        if (model->config().engram.enabled()) {
            const auto table = hy4::engram_table_source(reader, path, model->config(),
                                                        load.engram_table, false);
            options.engram_table = table.layout;
            options.engram_format = table.row_format;
        }

        using Outputs = std::vector<std::vector<std::uint16_t>>;
        const auto run = [&](hy4::Executor& executor) {
            Outputs outputs;
            const auto save_logits = [&] {
                const auto logits = executor.logits(1);
                std::vector<std::uint16_t> values(logits.ne[0]);
                CUDA_CHECK(cudaMemcpyAsync(values.data(), logits.data,
                                           values.size() * sizeof(values[0]),
                                           cudaMemcpyDeviceToHost, executor.head_stream()));
                CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
                outputs.push_back(std::move(values));
            };
            executor.reset(0);
            executor.forward(0, prompt, 1);
            save_logits();
            for (int step = 0; step < 3; ++step) {
                const std::uint32_t seq = 0;
                executor.decode({&seq, 1}, {&prompt[step], 1});
                save_logits();
                executor.check_experts();
            }
            return outputs;
        };

        Outputs eager_reference;
        {
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            eager_reference = run(executor);
        }
        Outputs graph_reference;
        {
            auto graph_options = options;
            graph_options.cuda_graphs = true;
            hy4::Executor executor(*model, device, graph_options);
            executor.warm_up();
            graph_reference = run(executor);
        }
        if (graph_reference != eager_reference) {
            std::cerr << "FAIL M4 graph/eager reference mismatch\n";
            return 1;
        }

        Outputs ready;
        std::uint64_t executions = 0;
        {
            const auto& cfg = model->config();
            const std::uint64_t capacity = std::uint64_t(options.max_context) *
                                           std::uint64_t(cfg.top_k_experts);
            if (capacity == 0 || capacity > std::numeric_limits<std::uint32_t>::max()) {
                std::cerr << "FAIL invalid ready-first fixture capacity\n";
                return 1;
            }
            hy4::Executor executor(*model, device, options);
            ninfer::hy41_t2::ReadyFirstScheduler::Options scheduler_options;
            scheduler_options.max_in_flight = 4;
            ninfer::hy41_t2::LocalReadyFirstController controller(
                std::uint32_t(capacity), std::uint32_t(cfg.num_experts), 4, scheduler_options);
            controller.set_deferred_binding(true);
            ninfer::hy41_t2::ControllerScope scope(&controller);
            executor.warm_up();
            ready = run(executor);
            executions = controller.executions();
        }
        if (executions == 0) {
            std::cerr << "FAIL ready-first controller never executed\n";
            return 1;
        }
        if (ready != eager_reference) {
            std::cerr << "FAIL ready-first real logits differ from M4 eager reference\n";
            return 1;
        }
        std::cout << "PASS ready-first real eager logits vs M4 eager/graph references; "
                     "graph-ready controller not exercised\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL ready-first real fixture: " << error.what() << '\n';
        return 1;
    }
#endif
}
